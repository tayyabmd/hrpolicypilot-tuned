# Production Deployment Guide

This guide covers deploying PolicyPilot to a single-host Linux production environment serving a 50–500 person company.

## 1. Architecture

```
[ Internet ] --HTTPS--> [ Caddy reverse proxy ] --HTTP--> [ policypilot-ui :8501 ]
                                                  \-----> [ policypilot-api :8000 ]
                                                                    |
                                                                    v
                                                          [ LM Studio :1234 ]
                                                                    |
                                                                    v
                                                          [ /var/lib/policypilot ]
                                                              chroma_db/
                                                              logs/
```

LM Studio runs on the host (or a sister VM on the same VLAN). Both PolicyPilot containers reach it via `host.docker.internal:1234`. **Never expose LM Studio to the internet.**

## 2. Host Sizing

| Component                | Recommended                              |
| ------------------------ | ---------------------------------------- |
| CPU                      | 8 vCPU (16 if running LM Studio on same host) |
| RAM                      | 16 GB (+ model RAM for LM Studio)        |
| Storage                  | 50 GB SSD for the OS + 20 GB for `chroma_db` and `logs` |
| Network                  | 1 Gbps internal, no public ingress to API/LM Studio |

## 3. Initial Setup

```bash
# As root or via sudo
adduser --disabled-password --gecos "" policypilot
usermod -aG docker policypilot
mkdir -p /var/lib/policypilot/{chroma_db,logs}
chown -R policypilot:policypilot /var/lib/policypilot

su - policypilot
git clone https://github.com/your-org/policypilot.git
cd policypilot
cp .env.example .env
# Edit .env — set strong API_KEY, ADMIN_PASSWORD, and LM_STUDIO_MODEL.
```

Bind-mount the persistent directories by editing `docker-compose.yml`:

```yaml
volumes:
  - /var/lib/policypilot/chroma_db:/data/chroma_db
  - /var/lib/policypilot/logs:/data/logs
```

Start:

```bash
docker compose up -d --build
docker compose exec api python scripts/seed_sample_data.py
```

## 4. Reverse Proxy and TLS (Caddy)

```caddyfile
policypilot.example.com {
    encode zstd gzip
    @api path /api/* /docs /openapi.json /redoc
    handle @api {
        reverse_proxy 127.0.0.1:8000
    }
    handle {
        reverse_proxy 127.0.0.1:8501
    }
}
```

Caddy obtains and renews Let's Encrypt certificates automatically.

## 5. Backups

Nightly cron on the host:

```bash
0 2 * * * tar czf /backup/policypilot-$(date +\%F).tgz \
    /var/lib/policypilot/chroma_db /var/lib/policypilot/logs
```

Retain at least 30 daily snapshots and weekly snapshots for the last 12 weeks. Test the restore procedure once per quarter.

## 6. Log Retention

`logs/audit.jsonl` rotates daily. Recommended retention windows:

| Log                       | Retention |
| ------------------------- | --------- |
| Application logs (`policypilot.log*`) | 30 days   |
| Audit logs (`audit-YYYY-MM-DD.jsonl`) | 7 years (or per local regulation) |
| Erasure log (`erasure.log`)           | Indefinite |

Erase old audit logs only after a documented review. Consider WORM storage for the audit directory.

## 7. Secrets and Credential Rotation

- Rotate `API_KEY` and `ADMIN_PASSWORD` quarterly. Roll the API key first in dependent integrations, then in `.env`, then `docker compose up -d`.
- Restrict `.env` to mode `600`, owner `policypilot`.
- Do not commit `.env` to source control.

## 8. DPDP / GDPR Right-to-Erasure Runbook

1. Ticket arrives via the privacy mailbox.
2. Verify the requester's identity per company policy.
3. SSH to the host as `policypilot`.
4. Run:
   ```bash
   docker compose exec api python -m policypilot.audit.viewer --delete-user "<user_id>"
   ```
5. Confirm the count printed and verify the entry appears in `logs/erasure.log`.
6. Reply to the ticket within the regulatory window (typically 30 days).

## 9. Monitoring

Minimum viable monitoring:

- **Liveness:** `GET /api/v1/health` every 60 s. Page on failure.
- **LM Studio reachability:** the `lm_studio_reachable` field of the health response.
- **Disk usage:** alert at 80% on `/var/lib/policypilot`.
- **Audit log growth:** alert if today's audit file is empty by 18:00 local — likely indicates the writer is broken.

## 10. Upgrading

```bash
git fetch --tags
git checkout v0.x.0
docker compose build
docker compose up -d
```

Migrations of the on-disk format will be called out in the changelog. Always snapshot `chroma_db/` and `logs/` before an upgrade.
