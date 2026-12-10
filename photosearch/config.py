"""TOML settings and platform defaults for the app."""

from dataclasses import dataclass, field, fields, replace
from ipaddress import IPv4Address
import json
import os
from pathlib import Path
import re
import secrets
import sys
import tomllib

from photosearch.models import DEVICES, model_registry
from photosearch.paths import replace_text, require_unlinked


TOML_STRING = r"""(?:\"\"\"(?:\\.|(?!\"\"\").)*\"\"\"|'{3}.*?'{3}|"(?:\\.|[^"\\])*"|'[^']*')"""
FOLDER_ASSIGNMENT = re.compile(
    rf"""(?m)^([ \t]*(?:folders|"folders"|'folders')[ \t]*=[ \t]*)\[((?:{TOML_STRING}|\#[^\r\n]*|[\s,])*)\]""",
    re.DOTALL,
)
FOLDER_ITEM = re.compile(rf"{TOML_STRING}|\#[^\r\n]*|,|\s+", re.DOTALL)


def default_paths():
    home = Path.home()
    if sys.platform == "darwin":
        return home / "Library/Preferences/photosearch/config.toml", home / "Library/Application Support/photosearch"
    if os.name == "nt":
        config = Path(os.environ.get("APPDATA", home / "AppData/Roaming"))
        data = Path(os.environ.get("LOCALAPPDATA", home / "AppData/Local"))
    else:
        config = Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config")
        data = Path(os.environ.get("XDG_DATA_HOME") or home / ".local/share")
    return config / "photosearch/config.toml", data / "photosearch"


@dataclass(frozen=True)
class Config:
    work_dir: str
    folders: tuple[str, ...] = ()
    model: str = "clipstral"
    device: str = "auto"
    port: int = 8240
    lan: bool = False
    lan_ip: str = ""
    passphrase: str = ""
    interval_seconds: int = 600
    upload_max_mb: int = 50
    evaluation: bool = False
    upload_max_pixels: int = 100_000_000
    embed_edge: int = 1024
    thumb_edge: int = 1024
    search_max_top: int = 100
    drive_enabled: bool = False
    drive_folders: tuple[str, ...] = ()
    drive_client_secret: str = ""
    drive_token: str = "drive-token.json"
    drive_thumb_edge: int = 512
    drive_concurrency: int = 4
    photos_enabled: bool = False
    photos_client_secret: str = ""
    photos_token: str = "photos-token.json"
    photos_thumb_edge: int = 512
    photos_concurrency: int = 4
    default_model: str = ""
    enabled_models: tuple[str, ...] | None = None
    models: dict = field(default_factory=dict)
    export_dir: str = "~/Pictures/photosearch-export"
    export_max_items: int = 1000
    export_max_bytes: int = 20_000_000_000
    mcp_allow_view: bool = False
    mcp_export_max_items: int = 200

    @property
    def search_model(self):
        return self.default_model or self.model


def load_config(path):
    with path.open("rb") as stream:
        values = tomllib.load(stream)
    unknown = values.keys() - {field.name for field in fields(Config)}
    if unknown:
        raise ValueError(f"不明な設定項目: {', '.join(sorted(unknown))}")
    config = Config(**({"work_dir": str(default_paths()[1])} | values))
    if not isinstance(config.models, dict):
        raise ValueError("models はモデル名ごとのテーブルで指定してください")
    registry = model_registry(config)
    if (not isinstance(config.default_model, str) or not isinstance(config.model, str)
            or config.search_model not in registry):
        raise ValueError("default_model または model は登録済みのモデルを指定してください")
    if config.enabled_models is not None and (
        not isinstance(config.enabled_models, (tuple, list))
        or any(not isinstance(key, str) or key not in registry for key in config.enabled_models)
        or len(set(config.enabled_models)) != len(config.enabled_models)
    ):
        raise ValueError("enabled_models は重複のない登録済みモデル名の配列で指定してください")
    if config.device not in DEVICES:
        raise ValueError(f"device: {', '.join(DEVICES)} から選んでください")
    for name in ("lan", "evaluation", "drive_enabled", "photos_enabled", "mcp_allow_view"):
        if type(getattr(config, name)) is not bool:
            raise ValueError(f"{name}: true または false を指定してください")
    for name in ("port", "interval_seconds", "upload_max_mb", "upload_max_pixels",
                 "embed_edge", "thumb_edge", "search_max_top", "drive_thumb_edge", "drive_concurrency",
                 "photos_thumb_edge", "photos_concurrency", "export_max_items", "export_max_bytes",
                 "mcp_export_max_items"):
        value = getattr(config, name)
        if type(value) is not int or value < 1 or (name == "port" and value > 65535):
            raise ValueError(f"{name}: 有効な正の整数を指定してください")
    if not isinstance(config.work_dir, str) or not config.work_dir.strip() or not isinstance(config.passphrase, str):
        raise ValueError("work_dir と passphrase は文字列で指定してください")
    if not isinstance(config.export_dir, str) or not config.export_dir.strip():
        raise ValueError("export_dir は書き出し先のパスを指定してください")
    if not isinstance(config.lan_ip, str):
        raise ValueError("lan_ip は PC の IPv4 アドレスを指定してください")
    if config.lan_ip:
        ip = IPv4Address(config.lan_ip)
        if ip.is_unspecified or ip.is_loopback or ip.is_multicast:
            raise ValueError("lan_ip は PC の LAN 側の IPv4 アドレスを指定してください")
    if not isinstance(config.folders, (list, tuple)) or any(not isinstance(s, str) or not s.strip() for s in config.folders):
        raise ValueError("folders は写真フォルダのパスの配列で指定してください")
    if not isinstance(config.drive_folders, (list, tuple)) or any(
        not isinstance(s, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", s) for s in config.drive_folders
    ):
        raise ValueError("drive_folders は Drive のフォルダ ID の配列で指定してください")
    for source in ("drive", "photos"):
        secret, token = f"{source}_client_secret", f"{source}_token"
        if (not isinstance(getattr(config, secret), str) or not isinstance(getattr(config, token), str)
                or not getattr(config, token).strip()):
            raise ValueError(f"{secret} と {token} は認証ファイルのパスを指定してください")
    return replace(config, folders=tuple(config.folders), drive_folders=tuple(config.drive_folders),
                   enabled_models=None if config.enabled_models is None else tuple(config.enabled_models))


def save_config(path, config, *, create=False):
    # JSON and TOML share the string escapes used by these values.
    def literal(value):
        return json.dumps(value, ensure_ascii=False)

    content = "".join(
        f"{field.name} = {literal(value)}\n"
        for field in fields(Config) if field.name != "models"
        if (value := getattr(config, field.name)) is not None
    )
    for key, values in config.models.items():
        content += f"\n[models.{literal(key)}]\n"
        content += "".join(f"{name} = {literal(value)}\n" for name, value in values.items())
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(content)
    else:
        replace_text(path, content)


def save_folders(path, folders, *, previous):
    path = require_unlinked(path)
    content = path.read_bytes().decode("utf-8")
    current = tomllib.loads(content)
    if tuple(current.get("folders", ())) != previous:
        raise ValueError("設定ファイルの folders が変更されました。serve を起動し直してください")

    def literal(value):
        return json.dumps(value, ensure_ascii=False).replace("\x7f", r"\u007f")

    expected = current | {"folders": list(folders)}
    for match in FOLDER_ASSIGNMENT.finditer(content):
        tokens = [token.group() for token in FOLDER_ITEM.finditer(match[2])]
        retained = list(folders)
        last = -1
        discard_comma = False
        for index, token in enumerate(tokens):
            if token.startswith(('"', "'")):
                value = tomllib.loads("value = " + token)["value"]
                if retained and value == retained[0]:
                    retained.pop(0)
                    last = index
                    discard_comma = False
                else:
                    tokens[index] = ""
                    discard_comma = True
            elif token == "," and discard_comma:
                tokens[index] = ""
                discard_comma = False
        if retained:
            tail = ", ".join(map(literal, retained))
            if "\n" in match[2]:
                newline = "\r\n" if "\r\n" in match[2] else "\n"
                if last >= 0 and "," not in tokens[last + 1:]:
                    tokens[last] += ","
                body = "".join(tokens)
                line, trailing = body.rsplit("\n", 1)
                if trailing.strip():
                    line, trailing = body, ""
                    line += newline
                else:
                    line += "\n"
                tokens = [line + trailing + "    " + tail + "," + newline + trailing]
            elif last == -1:
                tokens.insert(0, tail)
            else:
                # A trailing comma, when present, can also follow the added paths.
                tokens[last] += ", " + tail
        candidate = content[:match.start(2)] + "".join(tokens) + content[match.end(2):]
        try:
            if tomllib.loads(candidate) == expected:
                replace_text(path, candidate)
                return
        except tomllib.TOMLDecodeError:
            continue
    if "folders" not in current:
        newline = "\r\n" if "\r\n" in content else "\n"
        replace_text(path, f"folders = {literal(folders)}{newline}" + content)
        return
    raise ValueError("設定ファイルの folders を更新できません")


def with_passphrase(config):
    return config if config.passphrase else replace(config, passphrase=secrets.token_urlsafe(24))
