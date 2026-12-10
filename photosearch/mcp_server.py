"""Photo search tools for the local stdio MCP server."""

from contextlib import contextmanager
from pathlib import Path, PureWindowsPath
import re
from threading import Lock
from typing import Any, Literal
from urllib.parse import quote

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ImageContent, TextContent

from photosearch.export import Export, ExportRequest, absolute_path, export_lock
from photosearch.lock import file_lock
from photosearch.models import MODEL_NAME
from photosearch.query import FILTER_KEYS, query_response, request_server, search_filter, taken_date, valid_query
from photosearch.server import MCP_VIEW_DISABLED, MCP_VIEW_LIMIT, mcp_thumbnails

PUBLIC_ID = re.compile(r"folder:[0-9a-f]{64}|(?:drive|photos):[A-Za-z0-9._~+=-]+")
# Shared HTTP errors can contain filesystem details. Only forward these known messages.
PUBLIC_ERROR = re.compile(
    r"モデル [A-Za-z0-9_-]+ の有効な索引がありません"
    r"|この世代の索引に写真の埋め込みがありません"
    r"|選び直し待ちです。この世代の索引に写真の埋め込みがありません"
    r"|書き出し中です"
    r"|書き出しの枚数上限は [0-9]+ 枚です"
    r"|書き出しの容量上限は [0-9]+ バイトです(?:（見積もり [0-9]+ バイト）)?"
    r"|MCP と serve の export_dir が一致しません"
)


def validate_ids(ids):
    if not ids or any(len(key) > 4096 or not PUBLIC_ID.fullmatch(key) for key in ids):
        raise ToolError("検索結果の写真 ID を指定してください")


def photo_result(row):
    identity = row["id"]
    if not PUBLIC_ID.fullmatch(identity):
        return None
    source = row["source"]
    if source == "folder":
        location = row["location"]
        if Path(location).is_absolute() or PureWindowsPath(location).anchor or ".." in Path(location).parts:
            location = ""
    else:
        escaped = quote(identity.split(":", 1)[1], safe="")
        location = (f"https://drive.google.com/open?id={escaped}" if source == "drive"
                    else f"https://photos.google.com/lr/photo/{escaped}")
    return {"id": identity, "source": source, "location": location, "score": row["score"],
            "taken_at": row.get("taken_at") if taken_date(row.get("taken_at")) else None,
            **({"folder_id": row["folder_id"]} if source == "folder" and "folder_id" in row else {})}


def create_server(app):
    config, work_dir = app.config, app.work_dir
    server = MCPServer("photosearch")
    local_lock = Lock()

    @contextmanager
    def local_indexes():
        # Reload the current generation, while keeping PhotoApp's cached encoders.
        with local_lock:
            app.restore(load_encoder=False)
            with app.search_snapshot() as engines:
                yield engines

    def search(action, params, top, model):
        if top < 1:
            raise ToolError("top は正の整数を指定してください")
        top = min(top, config.search_max_top)
        key = config.search_model if model is None else model
        if not MODEL_NAME.fullmatch(key):
            raise ToolError("登録済みのモデル名を指定してください")
        params.update(model=key, top=top)
        try:
            data = request_server(work_dir, action, params)
            if data is None:
                with local_indexes() as engines:
                    data = query_response(action, params, engines, work_dir, app.roots,
                                          config.search_model, config.search_max_top, saved_encoder=app.saved_encoder)
        except ValueError as error:
            if PUBLIC_ERROR.fullmatch(str(error)):
                raise ToolError(str(error)) from None
            raise
        photos = [photo for row in data["results"][key] if (photo := photo_result(row)) is not None]
        return {"model": key, "photos": photos, "has_more": data["has_more"]}

    @server.tool()
    def search_photos(query: str, model: str | None = None, top: int = 20,
                      source: Literal["folder", "drive", "photos"] | None = None,
                      date_from: str | None = None, date_to: str | None = None,
                      folder: str | None = None) -> dict[str, Any]:
        """文で写真を探し、公開 ID・撮影日・入口・点数・相対パスまたはリンクを返す。
        query は検索文、model はモデル名（省略時は既定）、top は最大件数（既定 20、設定上限あり）。
        source は folder / drive / photos、folder は入口の ID、日付は両端を含む YYYY-MM-DD。
        例 search_photos(query="上高地の山", top=10, source="folder")。

        Search by text and return public IDs, capture dates, sources, scores and relative paths or links.
        query is the search text, model is optional, and top defaults to 20 and is capped by settings.
        Filter by source, folder ID, and inclusive capture dates (YYYY-MM-DD).
        Example: search_photos(query="mountains", top=10, date_from="2026-01-01").
        """
        values = (source, folder, date_from, date_to)
        params = {key: value for key, value in zip(FILTER_KEYS, values) if value is not None}
        try:
            params["q"] = valid_query(query)
            search_filter(params, app.roots)
        except ValueError as error:
            raise ToolError(str(error)) from None
        return search("search", params, top, model)

    @server.tool()
    def similar_photos(photo_id: str, model: str | None = None, top: int = 20) -> dict[str, Any]:
        """photo_id は検索で得た公開 ID。model の同世代の埋め込みで似た写真を探す。
        model の省略時は既定、top は最大件数（既定 20、設定上限あり）。
        例 similar_photos(photo_id="drive:abc123", top=5)。

        Find similar photos with embeddings from one generation of model (defaults to the configured model).
        Use a public photo_id from search. top is the result limit (default 20, capped by settings).
        Example: similar_photos(photo_id="drive:abc123", top=5).
        """
        validate_ids([photo_id])
        return search("similar", {"id": photo_id}, top, model)

    @server.tool(structured_output=False)
    def view_photos(photo_ids: list[str]) -> list[TextContent | ImageContent]:
        """photo_ids に検索結果の公開 ID を最大 8 件指定し、保存済みの長辺 512 以下の縮小版を見る。
        mcp_allow_view = true のときだけ使える。画像が AI に送られる。
        例 view_photos(photo_ids=["drive:abc123"])。

        View stored thumbnails (long edge at most 512 px). Pass up to eight public photo_ids from search.
        Enabled only with mcp_allow_view = true. Images are sent to the AI provider.
        Example: view_photos(photo_ids=["drive:abc123"]).
        """
        if not config.mcp_allow_view:
            return [TextContent(type="text", text=MCP_VIEW_DISABLED)]
        if not 1 <= len(photo_ids) <= MCP_VIEW_LIMIT:
            raise ToolError(f"写真 ID を 1〜{MCP_VIEW_LIMIT} 件指定してください")
        validate_ids(photo_ids)
        data = request_server(work_dir, "mcp/view", {}, body={"ids": photo_ids})
        if data is None:
            with local_indexes() as engines:
                data = mcp_thumbnails(config, work_dir, engines, photo_ids)
        if "message" in data:
            return [TextContent(type="text", text=MCP_VIEW_DISABLED)]
        result = []
        for identity, image in zip(photo_ids, data["images"], strict=True):
            text = identity if image else f"{identity}: 保存済みの縮小版がありません"
            result.append(TextContent(type="text", text=text))
            if image:
                result.append(ImageContent(type="image", mime_type="image/jpeg", data=image))
        return result

    @server.tool()
    def export_photos(photo_ids: list[str], name: str, size: Literal["original", "thumb"] = "original",
                      naming: Literal["original", "date"] = "original") -> dict[str, Any]:
        """photo_ids は公開 ID の配列、name は export_dir の下に作るフォルダ名。
        size は original（既定）か thumb、naming は original（既定）か date（撮影日時と連番）。
        例 export_photos(photo_ids=["drive:abc123"], name="上高地", size="thumb")。

        Export public photo_ids to a new folder named name under export_dir.
        size is original (default) or thumb. naming is original (default) or date (timestamp and sequence).
        Returns the folder, number written and reasons for skipped photos.
        Example: export_photos(photo_ids=["drive:abc123"], name="mountains", size="thumb").
        """
        body = {"ids": photo_ids, "name": name, "size": size, "naming": naming}
        try:
            request = ExportRequest.parse(body, min(config.mcp_export_max_items, config.export_max_items))
        except ValueError as error:
            raise ToolError(str(error)) from None
        validate_ids(photo_ids)
        try:
            data = request_server(work_dir, "export/mcp", {}, body={
                **body, "export_dir": str(absolute_path(config.export_dir)), "max_bytes": config.export_max_bytes,
            })
            if data is None:
                with (
                    export_lock(work_dir),
                    file_lock(work_dir / ".snapshots.lock", shared=True),
                    local_indexes() as engines,
                ):
                    data = Export(app, engines, request).folder()
        except (OSError, ValueError, RuntimeError) as error:
            message = str(error)
            if PUBLIC_ERROR.fullmatch(message):
                raise ToolError(message) from None
            if message.startswith("書き出し API との通信が中断しました:"):
                raise ToolError("書き出し API との通信が中断しました。書き出し先を確認してください") from None
            raise ToolError("書き出しに失敗しました。書き出し先の設定・リンク・権限を確認してください") from None
        return {"folder": data["folder"], "count": data["count"], "skipped": [
            {"id": item["id"], "reason": item["reason"] if not re.search(r"[/\\]", item["reason"])
             else "写真を取得できませんでした"}
            for item in data["skipped"]
        ]}

    @server.tool()
    def index_status() -> dict[str, Any]:
        """引数なし。索引の枚数、モデルごとの名前・世代・枚数・選び直し待ち、更新中かを返す。
        例 index_status()。

        No arguments. Report the total photo count, model names, generations, counts and pending reselections.
        Also reports whether an update is running. Example: index_status().
        """
        data = request_server(work_dir, "status", {})
        if data is None:
            writer = work_dir / ".index-writer.lock"
            try:
                with file_lock(writer, blocking=False, readonly=True) as acquired:
                    updating = not acquired
            except FileNotFoundError:
                updating = False
            with local_indexes() as engines:
                count = len({row["path"] for engine in engines.values() for row in engine.index.rows})
                models = app.statuses(engines)
        else:
            count, models = data["count"], data["models"]
            updating = data["progress"] is not None or (data.get("picker") or {}).get("state") == "importing"
        return {"count": count, "updating": updating, "models": [
            {field: row[field] for field in ("name", "generation", "count", "reselect_pending")}
            for row in models
        ]}

    return server
