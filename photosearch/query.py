"""The search response shared by HTTP and the command line."""

from dataclasses import replace
from datetime import date
from http.client import HTTPConnection, HTTPException
import hashlib
import hmac
import json
import os
import re
import secrets
from urllib.parse import urlencode

from photosearch.index import legacy_generation
from photosearch.paths import require_unlinked
from photosearch.search import folder_id, load_index, photo_id, photo_root, photo_source, public_photo, read_jsonl, validate_compatibility
from photosearch.sources.picker import PhotosPickerSource
from photosearch.storage import active_folder, has_index, model_folder


def load_labels(work_dir):
    path = work_dir / "labels.jsonl"
    try:
        return {row["query"]: set(row["paths"]) for row in read_jsonl(path)}
    except FileNotFoundError:
        return {}


def valid_query(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 2000 or len(value.splitlines()) != 1:
        raise ValueError("検索文は1行で入力してください（2000文字以内）")
    return value.strip()


FILTER_KEYS = ("source", "folder", "date_from", "date_to")
DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
FOLDER_ID = re.compile(r"[0-9a-f]{64}")
TAKEN_AT = re.compile(
    r"[0-9]{4}[:-][0-9]{2}[:-][0-9]{2}"
    r"(?:[ T][0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]+)?(?:Z|[+-][0-9]{2}:?[0-9]{2})?)?"
)


def parse_date(value):
    if value is None:
        return None
    if isinstance(value, str) and DATE.fullmatch(value):
        try:
            return date.fromisoformat(value)
        except ValueError:
            pass
    raise ValueError("日付は YYYY-MM-DD で指定してください")


def taken_date(value):
    if isinstance(value, str) and TAKEN_AT.fullmatch(value):
        try:
            return date.fromisoformat(value[:10].replace(":", "-"))
        except ValueError:
            pass
    return None


def search_filter(params, roots):
    source, folder, start, end = (params.get(key) for key in FILTER_KEYS)
    if source is not None and source not in ("folder", "drive", "photos"):
        raise ValueError("source は folder、drive、photos のいずれかを指定してください")
    if folder is not None and (not isinstance(folder, str) or not FOLDER_ID.fullmatch(folder)):
        raise ValueError("folder は入口の ID を指定してください")
    start, end = parse_date(start), parse_date(end)
    if start and end and start > end:
        raise ValueError("date_from は date_to 以前の日付を指定してください")
    if not any((source, folder, start, end)):
        return None
    selected = next((root for root in roots if folder_id(root) == folder), None) if folder else None

    def matches(row):
        kind = photo_source(row["path"])
        if source and kind != source:
            return False
        if folder and (selected is None or kind != "folder" or photo_root(row["path"], roots) != selected):
            return False
        if start or end:
            taken = taken_date(row.get("taken_at"))
            return taken is not None and (start is None or taken >= start) and (end is None or taken <= end)
        return True

    return matches


def picker_ids(work_dir):
    return {"photos:" + key for key in PhotosPickerSource(work_dir, None).records()}


def model_status(config, work_dir, specs, enabled, engines, live_picker_ids):
    records = picker_ids(work_dir) if config.photos_enabled else set()
    result = []
    for key, spec in specs.items():
        if key in engines:
            index = engines[key].index
        elif has_index(active_folder(model_folder(work_dir, key))):
            index = load_index(work_dir, key)
        else:
            index = None
        generation = (
            index.meta.get("generation") or legacy_generation(key, index, spec)["generation"]
        ) if index is not None else None
        indexed = {row["path"] for row in index.rows} if index is not None else set()
        result.append({"name": key, "kind": spec.kind, "enabled": key in enabled,
                       "generation": generation, "count": len(indexed),
                       "reselect_pending": len(records - indexed - live_picker_ids)})
    return result


def query_response(action, params, engines, work_dir, roots, default_model, max_top, *,
                   saved_encoder=None, all_models=False):
    try:
        top = int(params.get("top", 20))
    except (TypeError, ValueError):
        top = 0
    if top < 1:
        raise ValueError("top は正の整数を指定してください")
    top = min(top, max_top)
    model, compare = params.get("model"), params.get("compare")
    if compare is not None:
        keys = compare.split(",")
        if action != "search" or model is not None or len(keys) != 2 or len(set(keys)) != 2:
            raise ValueError("compare は異なる2つのモデル名をカンマで指定してください")
    elif model is not None:
        keys = [model]
    elif action == "search" and all_models:
        keys = list(engines)
    else:
        keys = [default_model]
    matches = search_filter(params, roots)
    result, has_more = {}, {}
    if action == "search":
        query = valid_query(params.get("q"))
        labels = sorted({photo_id(path) for path in load_labels(work_dir).get(query, ())})
    else:
        identity = params.get("id")
        if not identity:
            raise ValueError("写真 ID を指定してください")
    for key in keys:
        if key not in engines:
            raise ValueError(f"モデル {key} の有効な索引がありません")
        engine = engines[key]
        if action == "search":
            if engine.encoder is None and engine.index.rows:
                encoder = saved_encoder(key, engine.index.meta)
                validate_compatibility(engine.index.meta, encoder.meta)
                engine = replace(engine, encoder=encoder)
            rows = engine.search(query, top + 1, matches=matches)
        else:
            if (identity.startswith("photos:") and not any(row["path"] == identity for row in engine.index.rows)
                    and identity in picker_ids(work_dir)):
                raise ValueError("選び直し待ちです。この世代の索引に写真の埋め込みがありません")
            rows = engine.similar(identity, top + 1, matches=matches)
        result[key] = [public_photo(row, roots) for row in rows[:top]]
        has_more[key] = len(rows) > top
    data = {"results": result, "has_more": has_more}
    if action == "search":
        data["labels"] = labels
    return data


def instance_proof(token, challenge):
    return hmac.new(token.encode("ascii"), ("photosearch:" + challenge).encode("ascii"), hashlib.sha256).hexdigest()


def request_server(work_dir, action, params, *, body=None, receive=None):
    try:
        state = json.loads(require_unlinked(work_dir / "serve.json").read_text(encoding="utf-8"))
        port, pid = state["port"], state["pid"]
        if type(port) is not int or not 0 < port <= 65535 or type(pid) is not int or pid < 1:
            return None
        if os.name != "nt":
            os.kill(pid, 0)
        token = require_unlinked(work_dir / "api-token").read_text(encoding="ascii").strip()
        if not token:
            return None
    except (OSError, KeyError, TypeError, ValueError):
        return None
    connection = HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        challenge = secrets.token_hex(32)
        connection.request("GET", "/api/status", headers={"X-Photosearch-Challenge": challenge})
        proof = connection.getresponse()
        signature = proof.getheader("X-Photosearch-Proof", "")
        proof.read()
        if proof.status != 204 or not hmac.compare_digest(signature, instance_proof(token, challenge)):
            connection.close()
            return None
        # Allow model inference to take longer than the local discovery probe.
        connection.close()
        connection.timeout = 300
        headers = {"Authorization": f"Bearer {token}"}
    except (OSError, HTTPException):
        connection.close()
        return None
    try:
        if body is None:
            connection.request("GET", f"/api/{action}?" + urlencode(params), headers=headers)
        else:
            headers["Content-Type"] = "application/json"
            connection.request("POST", f"/api/{action}", body=json.dumps(body).encode("utf-8"), headers=headers)
        response = connection.getresponse()
        if receive is not None and response.status == 200:
            return receive(response)
        payload = response.read()
    except (OSError, HTTPException) as error:
        if body is not None:
            raise RuntimeError(f"書き出し API との通信が中断しました: {error}") from error
        return None
    finally:
        connection.close()
    if response.status == 401 and body is None:
        return None
    try:
        data = json.loads(payload)
    except ValueError:
        if response.status != 200 and body is not None:
            raise ValueError(f"書き出し API のエラー: HTTP {response.status}") from None
        raise
    if response.status != 200:
        label = "書き出し" if body is not None else "検索"
        raise ValueError(data.get("error", f"{label} API のエラー: HTTP {response.status}"))
    return data
