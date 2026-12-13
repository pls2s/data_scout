from __future__ import annotations

import json
from typing import Any

SUPPORTED_TOOLS={"crossref","datacite"}
SUPPORTED_MODES={"quick","standard","deep"}
REQ=("title","url","year","source")


def load(raw:Any)->dict[str,Any]|None:
 t=raw.strip() if isinstance(raw,str) else raw
 if not t:return None
 if isinstance(t,str):
  try:return json.loads(t)
  except Exception:return None
 return t if isinstance(t,dict) else None


def text(v:Any)->str:
 return "" if v is None else str(v).strip()


def mode(v:Any)->str:
 m=text(v).lower() or "standard"
 return m if m in SUPPORTED_MODES else "standard"


def tool(v:Any)->str:
 t=text(v).lower()
 return t if t in SUPPORTED_TOOLS else ""


def request(payload:dict[str,Any])->dict[str,str]:
 q=text(payload.get("question") or payload.get("query") or payload.get("research_question"))
 return {"tool":("datacite" if any(ord(c)>127 for c in q) else "crossref"),"query":q}


def record(row:Any)->tuple[dict[str,Any]|None,str|None]:
 if not isinstance(row,dict):return None,"malformed record"
 r={k:text(row.get(k)) for k in REQ}
 if not r["title"] or not r["url"]:return None,"missing title or url"
 r["year"]=text(row.get("year"))
 r["source"]=text(row.get("source"))
 return r,None


def collect(items:Any)->tuple[list[dict[str,Any]],list[dict[str,Any]]]:
 rows=items if isinstance(items,list) else []
 keep=[];rej=[];seen=set()
 for row in rows:
  rec,why=record(row)
  if why:
   rej.append({"raw":row,"rejected_reason":why});continue
  u=rec["url"]
  if u in seen:
   rej.append({"raw":row,"rejected_reason":"duplicate url"});continue
  seen.add(u);keep.append(rec)
 return keep,rej


def summarize(items:Any)->dict[str,int]:
 keep,rej=collect(items)
 return {"records":len(keep),"rejected":len(rej),"duplicates":len([x for x in rej if x["rejected_reason"]=="duplicate url"])}


"""Usage:
- load(stdin_text) to parse untrusted JSON safely.
- request(payload) to build a deterministic tool query.
- collect(results) to normalize, deduplicate, and track rejected records.
- mode/tool/text helpers are shared by main and worker modules.
No live network, subprocess, or file writes are performed here."""
