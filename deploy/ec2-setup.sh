#!/bin/bash
set -euo pipefail

# EC2 setup script for RFC RAG deployment (Amazon Linux 2023 / t2.micro)
# Run as root or with sudo

echo "=== Installing Docker ==="
dnf update -y
dnf install -y docker
systemctl enable docker
systemctl start docker

echo "=== Installing Docker Compose ==="
curl -SL "https://github.com/docker/compose/releases/latest/download/docker-compose-linux-$(uname -m)" \
  -o /usr/local/bin/docker-compose
chmod +x /usr/local/bin/docker-compose

echo "=== Creating app directory ==="
mkdir -p /opt/rfc-rag/data/chroma_db /opt/rfc-rag/data/rfcs

echo "=== Setup complete ==="
echo ""
echo "Next steps:"
echo "  1. Upload the pre-built ChromaDB index to /opt/rfc-rag/data/chroma_db/"
echo "  2. Upload RFC text files to /opt/rfc-rag/data/rfcs/"
echo "  3. Copy deploy/docker-compose.yml to /opt/rfc-rag/"
echo "  4. Create /opt/rfc-rag/.env with your Bedrock credentials (or use local providers)"
echo "  5. Run: cd /opt/rfc-rag && docker-compose up -d"
echo ""
echo "Security group: open port 80 (or 8000) inbound"
echo "IAM role: attach policy for bedrock:InvokeModel if using Bedrock"
