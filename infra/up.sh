#!/usr/bin/env bash
# Bring the whole AWS stack up (or apply changes to it), then hand off to CI to
# build/push images and publish the frontend. Extra args go to `terraform apply`
# (e.g. ./up.sh -auto-approve).
set -euo pipefail
cd "$(dirname "$0")"

[ -f terraform.tfvars ] || { echo "✗ infra/terraform.tfvars missing — copy terraform.tfvars.example"; exit 1; }
[ -f secrets.env ]      || { echo "✗ infra/secrets.env missing — copy secrets.env.example"; exit 1; }
set -a; source secrets.env; set +a

terraform init -input=false >/dev/null
terraform apply "$@"

BUCKET=$(terraform output -raw frontend_bucket)
DIST_ID=$(terraform output -raw cloudfront_distribution_id)
CF_DOMAIN=$(terraform output -raw cloudfront_domain)

if command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then
  # The distribution ID is new on every fresh `up`; the frontend workflow reads both.
  gh secret set FRONTEND_S3_BUCKET --body "$BUCKET"
  gh secret set CLOUDFRONT_DISTRIBUTION_ID --body "$DIST_ID"
  gh workflow run build-and-push.yml   # images → ECR, then rolls both services
  gh workflow run deploy-frontend.yml  # React build → S3, CloudFront invalidation
  echo "✓ CI triggered — watch with: gh run list --limit 4"
else
  echo "gh CLI not available/authenticated — do these by hand:"
  echo "  repo secrets: FRONTEND_S3_BUCKET=$BUCKET  CLOUDFRONT_DISTRIBUTION_ID=$DIST_ID"
  echo "  then run the build-and-push and deploy-frontend workflows from the Actions tab"
fi

# Repoint the Cloudflare CNAME at this distribution (new hostname after every
# down/up). Optional: needs CLOUDFLARE_API_TOKEN (Zone → DNS → Edit, this zone
# only) and CLOUDFLARE_ZONE_ID in secrets.env.
DOMAIN=$(terraform output -raw site_url | sed -E 's#^https?://##')
DNS_NOTE="  • DNS: point the $DOMAIN record in Cloudflare at  $CF_DOMAIN"
if [ -n "${CLOUDFLARE_API_TOKEN:-}" ] && [ -n "${CLOUDFLARE_ZONE_ID:-}" ] && [ "$DOMAIN" != "$CF_DOMAIN" ]; then
  cf() {
    curl -fsS -H "Authorization: Bearer $CLOUDFLARE_API_TOKEN" -H "Content-Type: application/json" \
      "$@"
  }
  API="https://api.cloudflare.com/client/v4/zones/$CLOUDFLARE_ZONE_ID/dns_records"
  if RECORD_ID=$(cf "$API?type=CNAME&name=$DOMAIN" | jq -er '.result[0].id'); then
    # proxied=false: CloudFront terminates TLS with the ACM cert.
    if cf -X PATCH "$API/$RECORD_ID" \
        --data "{\"content\":\"$CF_DOMAIN\",\"proxied\":false}" >/dev/null; then
      DNS_NOTE="  • DNS: $DOMAIN → $CF_DOMAIN updated in Cloudflare"
    else
      DNS_NOTE="$DNS_NOTE  (Cloudflare update failed)"
    fi
  else
    DNS_NOTE="$DNS_NOTE  (Cloudflare lookup failed — check the token, or that a CNAME for $DOMAIN exists)"
  fi
fi

cat <<EOF

Next:
$DNS_NOTE
  • The services will fail to start until CI has pushed the first images
    (~5–10 min); the CI deploy step then rolls them onto the new images.
  • Site: $(terraform output -raw site_url)
EOF
