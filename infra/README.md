# infra/ — the whole AWS stack as Terraform

One command brings the production stack up, one tears it down. Nothing runs
(or bills) between demos; the data lives in Supabase, outside AWS, so a
teardown loses nothing.

```bash
./infra/up.sh      # ~5 min Terraform + ~10 min CI (images, frontend)
./infra/down.sh    # ~10 min (CloudFront disable dominates)
```

## What it builds

```
 viewer ──HTTPS──▶ CloudFront ──┬── /*      ──OAC──▶ S3 (React build, private)
   (nimbusquant.tech, ACM)      │   (SPA rewrite: CloudFront Function)
                                └── /api/*  ──HTTP + secret header──▶ ALB
                                                                      │ SG: CloudFront prefix list only
                                                                      ▼
                                              ECS Fargate: backend (gunicorn, :8000)
                                              ECS Fargate: worker  (serial queue consumer)
                                                   │  task role → Bedrock (Claude, Titan embeddings)
                                                   │  exec role → ECR pull, logs, Secrets Manager
                                                   ▼
                                     Supabase Postgres + pgvector (external)
```

| File | Resources |
|---|---|
| `network.tf` | default VPC/subnets, security groups (ALB ← CloudFront prefix list; backend ← ALB; worker egress-only) |
| `alb.tf` | ALB, target group (`/api/health`), listener that 403s anything without the origin-verify header |
| `ecs.tf` | cluster (Fargate + Fargate Spot), log groups, task definitions, backend + worker services |
| `iam.tf` | execution role (ECR/logs/secrets), task role (Bedrock — reuses `deploy/iam/bedrock-task-role-policy.json`) |
| `secrets.tf` | Secrets Manager secrets, values written via **write-only** args (never in state) |
| `ecr.tf` | backend + worker repos, scan-on-push, keep-last-10 lifecycle |
| `frontend.tf` | private S3 bucket, OAC, CloudFront (two origins), SPA-rewrite function, ACM lookup |

**Design decisions worth knowing**

- **No NAT gateway / private subnets.** The DB and every API dependency are on
  the public internet, so a NAT (~$32/mo idle) would protect nothing. Tasks
  get public IPs; only the backend accepts inbound traffic, and only from the ALB.
- **CloudFront → ALB is HTTP, locked down** by the CloudFront origin-facing
  prefix list + a random `X-Origin-Verify` header. HTTPS on that hop would need
  a cert and DNS name for the ALB itself.
- **Worker deploys are stop-then-start** (`min 0% / max 100%`). The default
  overlap would let the new worker's startup reaper requeue the job the old
  worker is still running. `worker_desired_count` is validated to 0 or 1.
- **SPA routing via a CloudFront Function**, not 403/404 custom error
  responses — those are distribution-wide and would also turn the API's real
  404s (e.g. refresh → `no_snapshot`) into a 200 HTML page. (The hand-built
  distribution had neither, so a hard refresh on `/t/AAPL` hit S3's 403.)
- **Task defs pin `:latest`; CI rolls services** with `--force-new-deployment`,
  so deploys never create task-def revisions and Terraform never sees drift.
- **Not managed here (deliberately):** the ACM cert (free; re-validating DNS on
  every up would be manual), the GitHub OIDC deploy role
  (`deploy/iam/setup-github-oidc.sh` — account bootstrap CI needs to exist
  before the stack does), the Cloudflare zone itself (up.sh only repoints the
  existing CNAME).

## First-time setup

```bash
cd infra
cp terraform.tfvars.example terraform.tfvars   # sec_user_agent, domain_name
cp secrets.env.example secrets.env             # DATABASE_URL, POLYGON key
```

Requires Terraform ≥ 1.11, AWS credentials (`aws login`), and ideally an
authenticated `gh` CLI — `up.sh` uses it to update the `FRONTEND_S3_BUCKET` /
`CLOUDFRONT_DISTRIBUTION_ID` repo secrets and trigger the two workflows.

After every fresh `up`, the domain's CNAME must point at the new
`cloudfront_domain` output (a new distribution gets a new hostname). `up.sh`
does this itself when `CLOUDFLARE_API_TOKEN` (DNS-edit, scoped to the zone) and
`CLOUDFLARE_ZONE_ID` are set in `secrets.env`; otherwise it prints the target
to set by hand.

## Switching over from the hand-built stack (one time)

The Terraform stack reuses the cluster/service/ECR names CI expects, so the
old resources must go first. Delete, in this order:

1. **Express backend:** `aws ecs delete-express-gateway-service --service-arn <arn>`
   (also removes its ALB/target group), then delete the `ECS_INFRA_ROLE_ARN`
   repo secret so CI can never recreate it.
2. **Worker:** `aws ecs delete-service --cluster finance-agents --service finance-agents-worker --force`,
   then `aws ecs delete-cluster --cluster finance-agents`.
3. **CloudFront:** remove `nimbusquant.tech` from the old distribution's
   alternate domain names (an alias can only be on one distribution), then
   disable + delete it, and delete its S3 bucket.
4. **ECR:** `aws ecr delete-repository --force --repository-name finance-agents-backend` (and `-worker`).
5. **Secrets:** the old `finance-agents/polygon-key` clashes with the new name —
   `aws secretsmanager delete-secret --force-delete-without-recovery --secret-id finance-agents/polygon-key`.
   The two `multi-agent-finance-risk-analysis-dev/*` secrets don't clash; delete
   them once you no longer need the old stack.

Then `./infra/up.sh`. The old IAM roles (`ecsTaskExecutionRole`,
`financeAgentsTaskRole`, `ecsInfrastructureRoleForExpressServices`) cost
nothing and can stay or go.

CI auto-detects which stack is live: if `finance-agents-backend` exists as a
service in the `finance-agents` cluster it is force-redeployed; otherwise the
Express Mode step runs as before.

## Cost

Up: roughly the same as the hand-built stack (ALB ~$16–20/mo + Fargate for the
two tasks + Secrets Manager $0.40/secret/mo + pennies of CloudFront/S3/ECR),
plus Bedrock per run. Down: **$0** in AWS (the ACM cert and IAM are free).
Cheaper while up: `worker_use_spot = true`, or `backend_desired_count = 0` /
`worker_desired_count = 0` to pause compute (the ALB still bills).

## Future: edge rate limiting (WAF) — not implemented

Today the stack has no WAF, and that is deliberate. SQL injection is handled in
code: every query binds its values as `%s` parameters. DDoS is covered by AWS
Shield Standard, which comes with CloudFront. The abuse that matters — paid
pipeline runs — is gated in the app: enqueue rate limit, optional `API_KEYS`,
`DAILY_COST_BUDGET_USD`, refresh min-age. An edge rate limit would be an extra
layer, worth adding if the site gets real public traffic.

**Option A — paid WAF switch (simple).**
- New variable `enable_waf` (bool, default false) in `terraform.tfvars`. It is
  not an `up.sh` argument, so every `up` stays reproducible.
- New `waf.tf`, count-gated on `enable_waf`:
  - an `aws_wafv2_web_acl` with scope CLOUDFRONT, created through the
    `aws.us_east_1` provider;
  - default action allow;
  - one rate-based rule, aggregated by IP, with a scope-down to URI paths
    starting with `/api/`;
  - limit `waf_rate_limit` per 5 min, default 600 (the frontend polls every 3
    s, about 100 requests per 5 min per tab);
  - a 429 custom response, CloudWatch metrics and sampled requests.
- The distribution gets `web_acl_id = enable_waf ? arn : null`.
- `down.sh` needs no change: a WAF without a plan doesn't block deletion.
- Cost: $5/mo for the web ACL, $1/mo for the rule and $0.60 per million
  requests, prorated hourly — a few cents a day with up/down use.

**Option B — CloudFront Free flat-rate plan (WAF at $0, more moving parts).**
- Plans bundle WAF, IP rate limiting and DDoS protection for $0.
- Plans can be managed through the CLI/SDK (the PricingPlanManager API, service
  code `CloudFrontPlans`). AWS CLI 2.34.64 had no commands for it: upgrade
  first. No Terraform resource was found.
- Free plans activate immediately and **cancel immediately** (paid plans only
  cancel at month end).
- Limits: 3 Free plans per account, and AWS won't raise that. Monthly allowance
  of 1M requests and 100 GB.
- A distribution on a plan must have a web ACL, which can't be detached, and it
  **can't be deleted until the plan is cancelled**.
- Sketch:
  - Terraform owns the web ACL (rate rule) and attaches it, so `destroy`
    deletes it.
  - `up.sh` subscribes the distribution to Free after `apply`.
  - `down.sh` cancels the plan, then runs `terraform destroy`.
- Open questions to test by hand first: does subscribing create its own web
  ACL or modify the distribution (Terraform drift)?
- Risk: an interrupted `down.sh` leaves a live plan. Make `down.sh` cancel any
  plan on the distribution before every destroy.

**Lesson from the hand-built stack:** a console-made distribution on the Free
plan got a `CreatedByCloudFront-*` web ACL with 3 managed rule groups.
Cancelling the plan so the distribution could be deleted moved it to
pay-as-you-go. Deleting the distribution did **not** delete the web ACL, which
was left orphaned at about $8/mo until it was deleted by hand (Dec 2026). After
any plan cancellation, run `aws wafv2 list-web-acls --scope CLOUDFRONT --region
us-east-1`.
