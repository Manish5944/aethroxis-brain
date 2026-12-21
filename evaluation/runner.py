"""Evaluation runner: live API execution + offline scoring.

Live mode talks to a running Aethroxis Brain API (``--api``), uploads each
case's synthetic corpus into an isolated filename namespace, sends the
question(s) through ``/api/v1/chat``, records the actual provider/model/date,
removes the uploaded documents and scores the captured predictions.

Offline mode (``--predictions``) scores a previously captured JSONL file with
no network or model required. Model outputs are NEVER fabricated by this tool:
if the backend is down the case is recorded with an error and fails.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import quote, urlparse

from evaluation import __version__
from evaluation.schema import CATEGORIES, EvalCase, load_cases, write_jsonl
from evaluation.scoring import format_markdown, score_prediction, summarize

FRAMEWORK = "aethroxis-eval"
DEFAULT_DATASETS = Path(__file__).resolve().parent / "datasets"
DEFAULT_RESULTS = Path(__file__).resolve().parent / "results"


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _safe_detail(response) -> str:
    try:
        payload = response.json()
        if isinstance(payload, dict):
            detail = payload.get("detail")
            if isinstance(detail, str):
                return detail[:300]
            if detail is not None:
                return json.dumps(detail, ensure_ascii=False)[:300]
    except Exception:  # noqa: BLE001
        pass
    text = getattr(response, "text", "") or ""
    return str(text)[:300]


def _url(api_base: str, path: str) -> str:
    return api_base.rstrip("/") + path


def _error_prediction(case: EvalCase, error: str, latency_ms: Optional[float] = None,
                      date: Optional[str] = None) -> Dict[str, Any]:
    return {
        "id": case.id,
        "category": case.category,
        "language": case.language,
        "question": case.question,
        "answer": "",
        "citations": [],
        "retrieval_performed": False,
        "reasoning": "",
        "model": None,
        "provider": None,
        "profile": None,
        "usage": None,
        "degraded": False,
        "warnings": [],
        "latency_ms": latency_ms,
        "error": error,
        "conversation_id": None,
        "date": date or _utc_now().isoformat(timespec="seconds"),
    }


def _upload_corpus(http, api_base: str, headers: Dict[str, str], case: EvalCase,
                   timeout: float, uploaded: List[Tuple[str, str]]) -> None:
    """Upload the case corpus, appending each success to *uploaded*.

    The caller owns *uploaded*, so documents uploaded before a mid-way failure
    are still removed by its ``finally`` cleanup.
    """
    if not case.corpus:
        return
    domain = case.domain or "coding"
    for doc in case.corpus:
        source = f"{case.id}__{doc['source']}"
        body = doc["content"].encode("utf-8")
        if not body.endswith(b"\n"):
            body += b"\n"
        response = http.post(
            _url(api_base, "/api/v1/knowledge/upload"),
            headers=headers,
            data={"domain": domain},
            files={"file": (source, body, "text/markdown")},
            timeout=timeout,
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"corpus upload failed for {source}: HTTP {response.status_code}: "
                f"{_safe_detail(response)}"
            )
        uploaded.append((domain, source))


def _cleanup_corpus(http, api_base: str, headers: Dict[str, str],
                    uploaded: Sequence[Tuple[str, str]], timeout: float) -> None:
    for domain, source in uploaded:
        try:
            http.delete(
                _url(api_base, f"/api/v1/knowledge/documents/{domain}/{quote(source, safe='')}"),
                headers=headers,
                timeout=timeout,
            )
        except Exception:  # noqa: BLE001 - cleanup is best effort
            pass


def run_case(http, api_base: str, headers: Dict[str, str], case: EvalCase,
             timeout: float, now_fn) -> Dict[str, Any]:
    """Run one evaluation case against a live API and capture its prediction."""
    uploaded: List[Tuple[str, str]] = []
    try:
        _upload_corpus(http, api_base, headers, case, timeout, uploaded)
        conversation_id: Optional[str] = None
        response_data: Optional[Dict[str, Any]] = None
        latency_ms: Optional[float] = None
        turns = list(case.turns) + [case.question]
        for index, turn in enumerate(turns):
            payload: Dict[str, Any] = {"message": turn}
            if case.domain:
                payload["domain"] = case.domain
            if case.profile:
                payload["profile"] = case.profile
            if case.provider:
                payload["provider"] = case.provider
            if conversation_id:
                payload["conversation_id"] = conversation_id
            started = time.perf_counter()
            response = http.post(
                _url(api_base, "/api/v1/chat"), headers=headers, json=payload, timeout=timeout
            )
            elapsed = round((time.perf_counter() - started) * 1000.0, 1)
            if response.status_code != 200:
                return _error_prediction(
                    case,
                    f"HTTP {response.status_code}: {_safe_detail(response)}",
                    elapsed if index == len(turns) - 1 else None,
                    now_fn().isoformat(timespec="seconds"),
                )
            data = response.json()
            if not isinstance(data, dict):
                return _error_prediction(
                    case, "chat response was not a JSON object",
                    elapsed if index == len(turns) - 1 else None,
                    now_fn().isoformat(timespec="seconds"),
                )
            conversation_id = data.get("conversation_id") or conversation_id
            response_data = data
            if index == len(turns) - 1:
                latency_ms = elapsed
        assert response_data is not None
        citations = []
        for item in response_data.get("citations") or []:
            if isinstance(item, dict) and item.get("source"):
                citations.append({
                    "source": item.get("source"),
                    "domain": item.get("domain"),
                    "version": item.get("version"),
                })
        return {
            "id": case.id,
            "category": case.category,
            "language": case.language,
            "question": case.question,
            "answer": response_data.get("answer", "") or "",
            "citations": citations,
            "retrieval_performed": bool(response_data.get("retrieval_performed", False)),
            "reasoning": response_data.get("reasoning", "") or "",
            "model": response_data.get("model"),
            "provider": response_data.get("provider"),
            "profile": response_data.get("profile"),
            "usage": response_data.get("usage"),
            "degraded": bool(response_data.get("degraded", False)),
            "warnings": list(response_data.get("warnings") or []),
            "latency_ms": latency_ms,
            "error": None,
            "conversation_id": conversation_id,
            "date": now_fn().isoformat(timespec="seconds"),
        }
    except Exception as exc:  # noqa: BLE001
        return _error_prediction(
            case, f"{type(exc).__name__}: {exc}", None, now_fn().isoformat(timespec="seconds")
        )
    finally:
        _cleanup_corpus(http, api_base, headers, uploaded, timeout)


def _capture_run_metadata(http, api_base: str, headers: Dict[str, str],
                          timeout: float) -> Dict[str, Any]:
    health_response = http.get(_url(api_base, "/api/v1/health"), headers=headers, timeout=timeout)
    if health_response.status_code != 200:
        raise RuntimeError(
            f"health check failed: HTTP {health_response.status_code}: {_safe_detail(health_response)}"
        )
    health = health_response.json()
    status = health.get("status")
    if status not in ("healthy", "degraded"):
        raise RuntimeError(f"API is not ready for evaluation (status={status!r}): {health.get('error')}")
    model_info = health.get("model") or {}
    if not model_info.get("any_healthy"):
        raise RuntimeError(
            "no healthy inference backend is available; start the model server "
            "(scripts\\start.ps1) or configure a provider before running live evaluation"
        )
    models_response = http.get(_url(api_base, "/api/v1/models"), headers=headers, timeout=timeout)
    if models_response.status_code != 200:
        raise RuntimeError(
            f"could not read /api/v1/models: HTTP {models_response.status_code}: "
            f"{_safe_detail(models_response)}"
        )
    models = models_response.json() or {}
    embedder = health.get("embedder") or {}
    providers = []
    for provider in models.get("providers") or []:
        providers.append({
            "name": provider.get("name"),
            "kind": provider.get("kind"),
            "model": provider.get("model"),
            "healthy": provider.get("healthy"),
        })
    return {
        "framework": FRAMEWORK,
        "framework_version": __version__,
        "started_at": _utc_now().isoformat(timespec="seconds"),
        "api_base": api_base,
        "health": {
            "status": status,
            "embedder": {
                "active": embedder.get("active"),
                "dim": embedder.get("dim"),
                "fallback": embedder.get("fallback"),
                "neural_available": embedder.get("neural_available"),
            },
            "security_auth_mode": (health.get("security") or {}).get("auth_mode"),
        },
        "default_model": models.get("default_model"),
        "default_profile": models.get("default_profile"),
        "reasoning_mode": models.get("reasoning_mode"),
        "providers": providers,
        "active_provider": models.get("active"),
    }


def run_live(cases: Sequence[EvalCase], api_base: str = "http://127.0.0.1:8000",
             api_key: str = "", timeout: float = 180.0, http=None,
             now_fn=_utc_now) -> Dict[str, Any]:
    """Execute every case against a running API. ``http`` defaults to requests."""
    if http is None:
        import requests as http  # local import keeps offline scoring dependency-free
    headers: Dict[str, str] = {}
    if api_key:
        headers["X-API-Key"] = api_key
    meta = _capture_run_metadata(http, api_base, headers, timeout)
    predictions: List[Dict[str, Any]] = []
    for case in cases:
        predictions.append(run_case(http, api_base, headers, case, timeout, now_fn))
    observed = sorted({
        f"{p.get('provider') or '?'}/{p.get('model') or '?'}"
        for p in predictions
        if p.get("provider") or p.get("model")
    })
    meta["observed_models"] = observed
    meta["finished_at"] = now_fn().isoformat(timespec="seconds")
    meta["cases"] = len(cases)
    return {"meta": meta, "predictions": predictions}


def score_run(cases: Sequence[EvalCase], predictions: Sequence[Dict[str, Any]],
              meta: Optional[Dict[str, Any]] = None, now_fn=_utc_now) -> Dict[str, Any]:
    """Score predictions (matched by case id) and build a full report."""
    by_id: Dict[str, Dict[str, Any]] = {}
    duplicates: List[str] = []
    for prediction in predictions:
        case_id = prediction.get("id")
        if not isinstance(case_id, str):
            continue
        if case_id in by_id:
            duplicates.append(case_id)
            continue
        by_id[case_id] = prediction
    case_ids = {c.id for c in cases}
    unknown = sorted(k for k in by_id if k not in case_ids)
    results: List[Dict[str, Any]] = []
    missing: List[str] = []
    for case in cases:
        prediction = by_id.get(case.id)
        if prediction is None:
            missing.append(case.id)
            prediction = _error_prediction(case, "missing prediction")
        results.append(score_prediction(case, prediction))
    summary = summarize(results)
    failures = [r for r in results if not r["passed"]]

    report_meta = dict(meta or {})
    report_meta.setdefault("framework", FRAMEWORK)
    report_meta.setdefault("framework_version", __version__)
    report_meta["scored_at"] = now_fn().isoformat(timespec="seconds")
    observed = sorted({
        f"{r.get('provider')}/{r.get('model')}"
        for r in results
        if r.get("provider") or r.get("model")
    })
    if observed:
        report_meta["observed_models"] = observed
    report_meta["case_count"] = len(cases)
    report_meta["prediction_count"] = len(predictions)
    report_meta["missing_predictions"] = missing
    report_meta["unknown_predictions"] = unknown
    report_meta["duplicate_predictions"] = sorted(set(duplicates))
    return {
        "meta": report_meta,
        "summary": summary,
        "results": results,
        "failures": failures,
    }


# ------------------------------------------------------------------ file IO
def load_predictions(path: str | Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Load a predictions JSONL file (or a JSON document with 'predictions')."""
    path = Path(path)
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"predictions file is empty: {path}")
    meta: Dict[str, Any] = {}
    predictions: List[Dict[str, Any]] = []
    if text.startswith("{") or text.startswith("["):
        try:
            payload = json.loads(text)
        except json.JSONDecodeError:
            payload = None  # fall through to JSONL parsing
        if isinstance(payload, list):
            predictions = [p for p in payload if isinstance(p, dict)]
        elif isinstance(payload, dict):
            if isinstance(payload.get("predictions"), list):
                predictions = [p for p in payload["predictions"] if isinstance(p, dict)]
                meta = payload.get("meta") if isinstance(payload.get("meta"), dict) else {}
            elif "id" in payload:
                predictions = [payload]
        if predictions:
            return predictions, meta
    for lineno, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path.name}:{lineno}: invalid JSON: {exc}") from exc
        if not isinstance(row, dict) or "id" not in row:
            raise ValueError(f"{path.name}:{lineno}: prediction needs an 'id'")
        predictions.append(row)
    if not predictions:
        raise ValueError(f"no predictions found in {path}")
    return predictions, meta


def _derive_offline_meta(predictions: Sequence[Dict[str, Any]], meta: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(meta or {})
    out.setdefault("framework", FRAMEWORK)
    out.setdefault("framework_version", __version__)
    if not out.get("observed_models"):
        observed = sorted({
            f"{p.get('provider') or '?'}/{p.get('model') or '?'}"
            for p in predictions
            if p.get("provider") or p.get("model")
        })
        if observed:
            out["observed_models"] = observed
    dates = sorted({str(p.get("date")) for p in predictions if p.get("date")})
    if dates and not out.get("started_at"):
        out["started_at"] = dates[0]
    if not out.get("note"):
        out["note"] = "Scored from a saved predictions file (offline mode; no model was called)."
    return out


def _print_summary(report: Dict[str, Any]) -> None:
    meta = report.get("meta") or {}
    summary = report.get("summary") or {}
    print(f"Aethroxis evaluation - {meta.get('scored_at')}")
    models = meta.get("observed_models") or []
    if models:
        print(f"provider/model: {', '.join(str(m) for m in models)}")
    total = summary.get("total", 0)
    passed = summary.get("passed", 0)
    rate = float(summary.get("pass_rate") or 0.0)
    print(f"overall: {passed}/{total} passed ({rate:.1%})")
    for cat, bucket in (summary.get("categories") or {}).items():
        print(
            f"  {cat:<14} {bucket.get('passed', 0):>3}/{bucket.get('total', 0):<3} "
            f"pass={float(bucket.get('pass_rate') or 0.0):.1%} "
            f"kw={bucket.get('mean_keyword_score')} "
            f"cit_recall={bucket.get('mean_citation_recall')} "
            f"p95_ms={bucket.get('p95_latency_ms')}"
        )
    failures = report.get("failures") or []
    if failures:
        print("failed cases:")
        for item in failures[:30]:
            print(f"  - {item['id']} [{item['category']}]: {', '.join(item['reasons'])}")
        if len(failures) > 30:
            print(f"  ... and {len(failures) - 30} more (see report)")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m evaluation.runner",
        description="Run or score the Aethroxis Brain evaluation datasets.",
    )
    parser.add_argument("--datasets", default=str(DEFAULT_DATASETS),
                        help="directory containing *.jsonl datasets")
    parser.add_argument("--categories", default="",
                        help="comma-separated subset of categories (default: all)")
    parser.add_argument("--api", default="",
                        help="live run: base URL of a running Aethroxis API")
    parser.add_argument("--api-key", default=os.environ.get("AETHROXIS_EVAL_API_KEY", ""),
                        help="optional API key (or env AETHROXIS_EVAL_API_KEY)")
    parser.add_argument("--timeout", type=float, default=180.0,
                        help="per-request timeout in seconds")
    parser.add_argument("--predictions", default="",
                        help="offline mode: score an existing predictions JSON/JSONL file")
    parser.add_argument("--meta", default="",
                        help="offline mode: optional run metadata JSON file")
    parser.add_argument("--out", default=str(DEFAULT_RESULTS),
                        help="directory for report files (default: evaluation/results)")
    parser.add_argument("--no-write", action="store_true",
                        help="print the summary only; do not write report files")
    parser.add_argument("--min-pass-rate", type=float, default=None,
                        help="optional gate: exit 1 if overall pass rate is lower")
    args = parser.parse_args(argv)

    categories = [c.strip() for c in args.categories.split(",") if c.strip()] or None
    if categories:
        unknown = set(categories) - set(CATEGORIES)
        if unknown:
            print(f"error: unknown categories: {sorted(unknown)}", file=sys.stderr)
            return 2
    try:
        cases = load_cases(args.datasets, categories)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not cases:
        print("error: no evaluation cases selected", file=sys.stderr)
        return 2

    now = _utc_now
    stamp = now().strftime("%Y%m%dT%H%M%SZ")
    meta: Dict[str, Any] = {}
    predictions: List[Dict[str, Any]] = []
    live = False
    if args.predictions:
        try:
            predictions, file_meta = load_predictions(args.predictions)
        except (OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        meta = dict(file_meta)
        if args.meta:
            try:
                loaded = json.loads(Path(args.meta).read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    meta = {**loaded, **meta}
            except (OSError, ValueError) as exc:
                print(f"error: could not read --meta: {exc}", file=sys.stderr)
                return 2
        meta = _derive_offline_meta(predictions, meta)
        if not meta.get("note"):
            meta["note"] = "Scored from a saved predictions file (offline mode; no model was called)."
    elif args.api:
        live = True
        try:
            run = run_live(
                cases, api_base=args.api, api_key=args.api_key,
                timeout=args.timeout, now_fn=now,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"error: live evaluation could not start: {exc}", file=sys.stderr)
            return 2
        meta = run["meta"]
        predictions = run["predictions"]
    else:
        print("error: specify either --api URL (live run) or --predictions FILE (offline scoring)",
              file=sys.stderr)
        return 2

    report = score_run(cases, predictions, meta=meta, now_fn=now)
    _print_summary(report)

    if not args.no_write:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        if live:
            predictions_path = out_dir / f"eval_{stamp}_predictions.jsonl"
            write_jsonl(predictions_path, predictions)
        report_path = out_dir / f"eval_{stamp}_report.json"
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        markdown_path = out_dir / f"eval_{stamp}_report.md"
        markdown_path.write_text(format_markdown(report), encoding="utf-8")
        print(f"report: {report_path}")
        print(f"markdown: {markdown_path}")
        if live:
            print(f"predictions: {predictions_path}")

    if args.min_pass_rate is not None:
        rate = float((report.get("summary") or {}).get("pass_rate") or 0.0)
        if rate < args.min_pass_rate:
            print(
                f"gate failed: pass rate {rate:.1%} < required {args.min_pass_rate:.1%}",
                file=sys.stderr,
            )
            return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
