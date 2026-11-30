#!/bin/bash
# EC2 user-data script used to deploy QuantRAG on Amazon Linux 2023.
#
# Paste this into "Advanced details -> User data" when launching the instance.
# Replace the placeholder values BEFORE launching. Never commit real keys.
#
# Security group: allow inbound TCP 8080 only (no SSH needed; use
# EC2 Instance Connect / SSM if you need a shell).
set -euo pipefail
export HOME=/root

QUANTRAG_API_KEYS="CHANGE_ME_GENERATE_A_LONG_RANDOM_KEY"
OPENROUTER_API_KEY="CHANGE_ME_OPTIONAL_ONLY_NEEDED_FOR_/ask"
OPENROUTER_MODEL="openai/gpt-4o-mini"

dnf install -y git python3-pip
pip3 install uv

git clone https://github.com/akram-ehab-abdelhakam/quantrag-deploy /opt/quantrag
cd /opt/quantrag
/usr/local/bin/uv sync --frozen

# Secrets live in a root-only env file, not in the unit file or the repo.
install -m 600 /dev/null /etc/quantrag.env
cat > /etc/quantrag.env <<EOF
PORT=8080
QUANTRAG_REQUIRE_AUTH=1
QUANTRAG_API_KEYS=${QUANTRAG_API_KEYS}
OPENROUTER_API_KEY=${OPENROUTER_API_KEY}
OPENROUTER_MODEL=${OPENROUTER_MODEL}
EOF

cat > /etc/systemd/system/quantrag.service <<'EOF'
[Unit]
Description=QuantRAG API (FastAPI + MCP)
After=network-online.target

[Service]
WorkingDirectory=/opt/quantrag
EnvironmentFile=/etc/quantrag.env
ExecStart=/opt/quantrag/.venv/bin/python -m uvicorn quantrag.api:app --host 0.0.0.0 --port 8080 --workers 1
Restart=always

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable --now quantrag
