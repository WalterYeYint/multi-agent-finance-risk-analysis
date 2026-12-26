#!/usr/bin/env bash
# Destroy everything this stack created. Data is unaffected: the database is
# Supabase (outside AWS), and images/frontend are rebuilt by CI on the next up.
# Survives (free): the ACM certificate, the GitHub OIDC deploy role.
set -euo pipefail
cd "$(dirname "$0")"

# The write-only secret arguments need their variables even to plan a destroy.
[ -f secrets.env ] || { echo "✗ infra/secrets.env missing — copy secrets.env.example"; exit 1; }
set -a; source secrets.env; set +a

terraform init -input=false >/dev/null
terraform destroy "$@"

echo
echo "✓ Stack destroyed. The site is down until ./up.sh."
echo "  CloudFront takes ~5–15 min of the destroy to disable the distribution — that's normal."
