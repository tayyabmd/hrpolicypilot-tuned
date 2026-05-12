# API Examples

All endpoints except `/api/v1/health` require the `X-API-Key` header. Set `API_KEY` in your `.env` and use the same value below.

The interactive Swagger UI lives at `http://localhost:8000/docs` and is the easiest way to explore.

## Health

```bash
curl http://localhost:8000/api/v1/health
```

```json
{
  "status": "ok",
  "version": "0.1.0",
  "lm_studio_reachable": true,
  "vector_store_chunks": 87
}
```

## Ask a question

```bash
curl -X POST http://localhost:8000/api/v1/query \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "How many sick days do I get per year?",
    "user_id": "alice@acme.com"
  }'
```

```json
{
  "answer": "Employees receive 12 days of paid sick leave per calendar year, separate from annual leave [Source 1].",
  "citations": [
    {
      "source": "acme_employee_handbook.md",
      "section": "3.2 Sick Leave",
      "page": null,
      "snippet": "Employees receive 12 days of paid sick leave per calendar year ...",
      "score": 0.93
    }
  ],
  "confidence": 0.93,
  "refused": false,
  "model": "Llama-3.1-8B-Instruct",
  "response_time_ms": 1420
}
```

### Python

```python
import requests

resp = requests.post(
    "http://localhost:8000/api/v1/query",
    headers={"X-API-Key": "your-api-key"},
    json={
        "question": "How many sick days do I get per year?",
        "user_id": "alice@acme.com",
    },
    timeout=120,
)
resp.raise_for_status()
print(resp.json()["answer"])
```

## Upload a document

```bash
curl -X POST http://localhost:8000/api/v1/documents \
  -H "X-API-Key: $API_KEY" \
  -F "file=@./new_policy.pdf"
```

Returns `409 Conflict` if a document with the same SHA-256 has already been ingested.

## List documents

```bash
curl -H "X-API-Key: $API_KEY" http://localhost:8000/api/v1/documents
```

## Delete a document

```bash
curl -X DELETE \
  -H "X-API-Key: $API_KEY" \
  http://localhost:8000/api/v1/documents/<doc_id>
```

## Submit feedback

```bash
curl -X POST http://localhost:8000/api/v1/feedback \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "timestamp": "2026-05-11T09:32:14.123456+00:00",
    "user_id": "alice@acme.com",
    "feedback": "up"
  }'
```

## Query the audit log

```bash
curl -G \
  -H "X-API-Key: $API_KEY" \
  --data-urlencode "from=2026-05-01" \
  --data-urlencode "to=2026-05-11" \
  --data-urlencode "user_id=alice@acme.com" \
  --data-urlencode "page=1" \
  --data-urlencode "page_size=50" \
  http://localhost:8000/api/v1/audit
```

## Right-to-erasure

```bash
curl -X DELETE \
  -H "X-API-Key: $API_KEY" \
  http://localhost:8000/api/v1/audit/users/alice@acme.com
```

```json
{ "entries_removed": 17 }
```
