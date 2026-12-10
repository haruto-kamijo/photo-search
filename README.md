# photo-search

自分の PC の中で動く写真検索ツール。カメラで撮りためた写真を「夕方の海」「水族館のクラゲ」のような日本語の文で探し、選んだ写真をまとめて書き出せる。

- **写真は PC の外に出さない**：埋め込み（検索用のベクトル）も検索も手元で計算する。費用のかかる API は使わない
- **3 つの入口**：PC のフォルダ／Google ドライブ（元の写真は PC に保存しない）／Google フォト（Picker で選んだ写真）
- **3 つの使い方**：ブラウザの検索画面／コマンド（`photosearch search`）／Claude Code などの AI から（MCP サーバー）
- **モデルを選べる・比べられる**：標準は Clipstral（`mistralai/Mistral-Multimodal-Embed-1B`）と EmbeddingGemma 2（`google/embeddinggemma-2`）。設定で Hugging Face のほかのモデルや自作の埋め込みも足せる。画面で 2 つを並べて比べられる
- **探す → 選ぶ → 書き出す**：撮影日・場所ごとに束ねた結果、似た写真をたどる、選択トレイ、フォルダか ZIP への書き出し（一覧の CSV・JSON つき）

## 紹介記事

[【アドベントカレンダー10日目】撮った写真を日本語で探したくて、手元で動く写真検索ツール「photo-search」を作った（Qiita）](https://qiita.com/haruto-kamijo/items/b5e81099c786395c35bd)

## 動作環境

- Python 3.11 以上と [uv](https://docs.astral.sh/uv/)。macOS（Apple Silicon の GPU〈MPS〉で動作確認）。Windows・Linux は CPU・CUDA で動く作りだが、作者は確かめていない
- 初回の依存インストールとモデルの取得にはインターネット接続が要る（モデルは合わせて数 GB）

## 結果（作者の写真での比べ方）

作者のカメラの写真 1,034 枚（NIKON Z fc の JPEG。水族館が約 7 割）で、作者が 20 の文と正解を選び、2 つのモデルを比べた。**どちらでも探せるが、上位にまとめて当てる力は Clipstral のほうが上だった**。そのため標準のモデルは Clipstral にしている。

| モデル | 1 位の率 | 5 位以内の率 | 上位 10 の正解率 | 上位 20 の正解率 |
|---|---|---|---|---|
| EmbeddingGemma 2 | 0.9 | 0.95 | 0.43 | 0.36 |
| Clipstral | 1.0 | 1.0 | 0.57 | 0.46 |
| でたらめに並べたとき | 0.01 | 0.06 | 0.01 | 0.01 |

文ごとの上位 10 の正解率（正解の数は作者が選んだ枚数）

| 文 | 正解の数 | Gemma | Clipstral | 外れの中身 |
|---|---|---|---|---|
| あざらし | 24 | 0.4 | 1.0 | Gemma は草・岩・エイなど |
| 上高地の山 | 25 | 0.6 | 1.0 | Gemma は上高地以外の山（地名は見た目からわからない） |
| 水族館の映える写真 | 10 | 0.2 | 0.5 | 「映える」の判断は両方とも難しい |
| 虹色に発光するクラゲ | 16 | 0.5 | 1.0 | Gemma は光っていないクラゲ（「クラゲ」は取れて、色・光り方を取れない） |
| めだかの学校 | 2 | 0.2 | 0.2 | 正解が 2 枚なので 0.2 が上限。3 位から下は、Gemma は学校のような建物、Clipstral は小さな魚 |
| カツオ | 4 | 0.2 | 0.4 | 正解が 4 枚なので 0.4 が上限。外れは両方ともブリ・アジなど似た形の魚 |
| クジラ | 26 | 0.8 | 1.0 | イルカも正解にした（作者の判定：イルカはクジラの仲間）。Gemma の外れはアザラシ・アシカ |
| 骨格標本 | 1 | 0.1 | 0.1 | 正解が 1 枚なので 0.1 が上限。両方とも 1 位で当てた。2 位から下は、Gemma は透けたエビ・クラゲなど「白く細い形」、Clipstral はカニ・エビなど「脚の多い生き物」 |
| ダンクルオステウス | 1 | 0.0 | 0.1 | 古代魚の模型 1 枚。Clipstral は 1 位、Gemma は 178 位。Gemma の上位はチョウザメなど、古代魚らしい見た目の生きた魚 |
| 深海魚 | 6 | 0.1 | 0.4 | Clipstral は 1 位から深海魚の模型の展示。Gemma の最初の正解は 3 位で、上位はふつうの水槽の魚 |
| 富山市の看板 | 3 | 0.1 | 0.3 | 両方とも 1 位は「富山県富山市」の看板。Gemma の上位はほぼ全部が別の看板（道の駅など）で、「看板」は取れて「富山市」の文字までは読めていない。正解 3 枚のうち 2 枚は看板ではなく、富山市で撮った道路と雪山（作者の判定）で、Clipstral はそれを 2・3 位に出した |
| 水族館の入口 | 4 | 0.3 | 0.3 | 引き分け。両方とも上位 3 枚が同じ正解（アクアマリンふくしまの入口の看板・建物、上越水族館の看板）。4 位から下は両方ともイルカのプールなど屋外の展示 |
| ライトアップされた夜の庭 | 5 | 0.5 | 0.5 | 引き分け（両方とも正解 5 枚を全部上位 5 に入れた）。外れは、Gemma は夜の巨木と暗い水槽のクラゲ、Clipstral は夜の巨木・雪の木・工場夜景 |
| ラーメン | 1 | 0.1 | 0.1 | 正解が 1 枚なので 0.1 が上限。両方とも 1 位。2 位から下は、Gemma は 8 位までほぼ全部が別の料理、Clipstral は食べている人・上高地の景色が混ざる（数字に出ない差） |
| 橋 | 22 | 0.8 | 1.0 | 上高地の河童橋・木道と、雪の中の斜張橋。Clipstral は 1・2 位に斜張橋を出し、Gemma の上位 10 には出なかった。Gemma の外れは川の景色と建物の下の通路 |
| 群れで泳ぐ魚 | 28 | 1.0 | 0.8 | **Gemma が初めて上回った**。Gemma はイワシなど細かい魚の大群を上位にそろえた。Clipstral の外れは、数匹の熱帯魚が泳ぐ水槽 |
| 発車案内の電光掲示板 | 2 | 0.2 | 0.2 | 正解が 2 枚なので 0.2 が上限。両方とも 1・2 位。3 位から下は両方とも道の駅などの看板。Gemma は 7 位に線路と架線を出した |

- 写真は 1 人・1 台のカメラ・1,034 枚で、1 フォルダはほぼ 1 日の撮影（似た写真が続く）。文は 20。ほかの人の写真・文で同じ差が出るかは確かめていない
- 正解は作者が両モデルの上位 20 枚を見て選んだ。21 位より下は見ていないので、上位 10・20 の正解率は「上位に出たもののうち」の割合
- 数字は `results/measure_2026-12-10.json`

### 埋め込む画像の大きさを変えると

ドライブの縮小版のように、小さい画像から埋め込んだときに精度が落ちるかを測った（同じ 20 の文・同じ正解。`eval/measure_resize.py`）。

| 長辺 | Gemma 1 位 | Gemma p10 | Gemma p20 | Clipstral 1 位 | Clipstral p10 | Clipstral p20 |
|---|---|---|---|---|---|---|
| 1024 | 0.9 | 0.43 | 0.36 | 1.0 | 0.57 | 0.46 |
| 512 | 0.9 | 0.44 | 0.35 | 0.95 | 0.55 | 0.42 |
| 256 | 0.95 | 0.43 | 0.34 | 0.8 | 0.47 | 0.38 |

- **Clipstral は小さくすると落ちる。Gemma はほとんど変わらない**。Clipstral は 512 で「水族館の映える写真」の 1 位を外し、「あざらし」の上位 10 の正解が 10 → 6 枚に減った。256 では 1 位を外す文が 4 つになった
- そのため、ドライブの写真も長辺 1024 の縮小版を取って埋め込む（表示用に PC に残すのは 512）
- 21 位より下の写真は作者が見ていないので、小さくして新しく上位に出た写真が本当は正解だった分は数えていない（p10・p20 は少し低めに出うる）
- 数字は `results/resize_2026-12-10_clipstral.json`・`_gemma.json`

## 使い方

Python 3.11 以上と [uv](https://docs.astral.sh/uv/) を用意し、このリポジトリのフォルダで実行する。以下のコマンドは macOS・Windows・Linux 共通。初回の依存インストールとモデル取得にはインターネット接続が要る。

```sh
uv sync --frozen
uv run photosearch init --folder "写真フォルダの絶対パス"
uv run photosearch serve --download-model
```

1. `init` で設定ファイルを作る。`--folder` を繰り返すと複数の写真フォルダを登録できる。写真フォルダなしで始めて、画面から写真を送ってもよい。
2. `http://127.0.0.1:8240/` を開く。スマホからも使いたいときだけ、`serve --lan` で起動し（下の「LAN で使う」）、スマホを PC と同じ Wi-Fi につないで、起動時に表示される合言葉付き URL をブラウザで開く。ブラウザの「ホーム画面に追加」が使える場合はそこから登録できる。
3. 「索引 N 枚」が増えたら「夕方の海」のような日本語で検索する。写真を押すと拡大表示できる。「PC に送る写真」では複数枚を選べる。送った原本は `uploads/YYYY-MM-DD/` に保存され、索引の更新が始まる。

`--download-model` は手元にモデルがない初回だけ指定する。モデルの置き場所は Hugging Face の既定キャッシュで、`HF_HOME` を設定していればその配下になる。索引作成・検索は PC 内で処理する。

### LAN で使う

LAN の通信は HTTP で暗号化されない。信頼できる自宅の Wi-Fi などでだけ使い、合言葉入りの URL は人に見せない。ログイン後は URL から合言葉が消え、ブラウザは 30 日間有効なセッション ID を cookie に保存する。期限内ならサーバーを再起動しても使える。ホーム画面から開いたときに合言葉を求められたら、PC に表示されている合言葉を入力する。

合言葉を作り直すには `uv run photosearch passphrase --reset` を実行する。別の設定ファイルを使っている場合は `--config <ファイル>` も指定する。作り直すと既存のセッションがすべて無効になる。`serve` を起動し直し、新しい URL で開く。

### 設定

`init` は設定ファイルの場所を表示する。別の場所を使う場合は、各コマンドに `--config <ファイル>` を指定する。

| OS | 設定ファイル | 作業フォルダ |
| --- | --- | --- |
| macOS | `~/Library/Preferences/photosearch/config.toml` | `~/Library/Application Support/photosearch` |
| Windows | `%APPDATA%/photosearch/config.toml` | `%LOCALAPPDATA%/photosearch` |
| Linux | `$XDG_CONFIG_HOME/photosearch/config.toml`（未設定時は `~/.config` 配下） | `$XDG_DATA_HOME/photosearch`（未設定時は `~/.local/share` 配下） |

設定例。写真と作業フォルダのパスは PC に合わせて変える。空の `passphrase` で LAN を有効にすると、初回起動時にランダムな値が保存される。

```toml
folders = ["~/Pictures/カメラ", "~/Pictures/旅行"]
work_dir = "~/PhotoSearchData"
default_model = "clipstral"
enabled_models = ["clipstral", "gemma"]
device = "auto"
port = 8240
lan = false
lan_ip = ""
passphrase = ""
interval_seconds = 600
upload_max_mb = 50
upload_max_pixels = 100000000
evaluation = false
mcp_allow_view = false
mcp_export_max_items = 200
```

- 標準モデルは `clipstral` と `gemma`。従来の `model` も既定モデルの設定として使える。
- `enabled_models` を省くと、既定モデルと既存の索引がある登録モデルを更新する。`device = "auto"` は CUDA → MPS → CPU の順で選ぶ。
- `lan = true` または `serve --lan` のとき LAN からつながる。表示された IP がスマホと同じネットワークに属さない場合は、PC の LAN 側 IPv4 を `lan_ip` に書く。
- `uv run photosearch index` で画面を起動せず索引を更新できる。`serve` は起動時・送信後・指定した間隔（既定 600 秒）で更新する。JPEG・HEIC/HEIF・PNG・WebP を読み、変更があった写真を埋め込み直し、削除した写真を索引から外す。1 枚の送信上限の既定は 50 MB（50,000,000 バイト）かつ 100,000,000 画素。
- `--work-dir` で既存の作業フォルダを指定すれば、索引と `labels.jsonl` を引き継げる。指定中のフォルダと送信分は、取得できた一覧に合わせて更新する。一度この版で更新した作業フォルダでは、設定から外した入口の行を保存済みの全モデル・世代から外す。
- `embed_edge` と `thumb_edge` は、埋め込み用画像と表示用縮小版の長辺の上限（既定はどちらも 1024）。検索 API の `/api/search?top=N` はモデルごとの件数を指定する。省略時は 20 件で、`search_max_top`（既定 100）を上限とする。

### 画面で写真の入口を管理する

PC で起動時に表示された `http://127.0.0.1:…` を開き、「設定」→「写真の入口」で、写真のフォルダの絶対パスか `~/Pictures/旅行` のようなパスを入力して「追加」を押す。設定に保存され、裏で索引が更新される。「外す」は設定と索引から入口を外す操作で、元の写真はその場所に残る。

Google ドライブを設定で有効にすると、同じ画面でログインを始められる。読み取り権限を許可したあと、入口の一覧にログイン状態が反映される。LAN から開いた画面では入口の名前と件数を確認できる。

### モデルを足す

設定ファイルの先頭に `default_model` と `enabled_models` を書き、モデル定義を末尾に足す。標準の 2 つは定義を書かなくても使える。

```toml
default_model = "clipstral"
enabled_models = ["clipstral", "gemma", "custom", "local"]

[models.custom]
kind = "sentence-transformers"
repo = "example/image-text-model"
revision = ""  # 空欄なら手元のキャッシュの main。固定するならコミット ID
query_prompt = "search: "  # モデルが持つ名前を使うなら query_prompt_name を指定
image_prompt = ""
trust_remote_code = false

[models.local]
kind = "python"
factory = "my_embedder:create"
revision = "v1"  # 埋め込みを変えたら更新
```

Python の factory は引数なしで呼ばれ、`encode_images(images)` と `encode_texts(texts)` を持つオブジェクトを返す。画像は Pillow の画像、文は文字列で受け取り、それぞれ同じ次元の埋め込みを返す。以前の世代も同じ環境で検索する場合は、古い factory を呼べる別のモジュール名か関数名を設定する。信頼できる factory のみを登録する。 `trust_remote_code = true` はモデルが提供する Python コードを実行する許可なので、信頼できるコードと固定した revision に限って使う。標準の Clipstral は固定 revision と `true` を定義済み。

```sh
uv run photosearch models list
uv run photosearch models check local
uv run photosearch models check clipstral
```

`models check` は手元のモデルに合成画像 1 枚と文 1 つを渡して次元を表示する。 `models list` には有効なモデル、現在の世代、索引の枚数、Picker の選び直し待ちの枚数が出る。設定で埋め込みが変わると、索引更新が別の世代を作ってから切り替える。設定を変えたあとは `serve` を起動し直す。

### 文で検索する・似た写真を探す

```sh
uv run photosearch search "夕方の海" --model clipstral --top 20 --json
uv run photosearch search "夕方の海" --compare clipstral,gemma
uv run photosearch similar "<検索結果の ID>" --model clipstral --top 10
uv run photosearch search "夕方の海" --source drive --date-from 2026-01-01 --date-to 2026-12-31
```

モデルを省くと `default_model` を使う。 `similar` は指定した写真と同じ世代の画像埋め込みを比較する。 `--json` の応答形式は検索 API と同じ。コマンドは同じ作業フォルダで `serve` が動いていればローカル API を使い、届かなければ索引を読み込んでその場で計算する。従来の `python photosearch.py …` も同じコマンドを呼び出す。

`search` と `similar` では `--source folder|drive|photos`、`--folder <入口の ID>`、`--date-from YYYY-MM-DD`、`--date-to YYYY-MM-DD` で絞り込める。HTTP API の `/api/search` と `/api/similar` では `source`、`folder`、`date_from`、`date_to` を指定する。入口の ID は `GET /api/sources` の `folders[].id` または検索結果の `folder_id` で確認できる。日付は両端を含み、撮影日のない写真は日付を指定すると対象外になる。絞った写真から上位を選び、`has_more` はモデルごとに続きがあるかを示す。

### 選んだ写真を書き出す

`search --json` などで取得した写真 ID を 1 行ずつ並べたファイルか、検索文を指定する。`--ids -` なら標準入力を読む。

```sh
uv run photosearch export --ids ids.txt --to 旅の写真
uv run photosearch export --ids ids.txt --dest ./selected --size thumb
uv run photosearch export --query "夕方の海" --top 30 --model clipstral --zip ./selected.zip --naming date --json
```

- `--to` は `export_dir`（既定は `~/Pictures/photosearch-export`）の下にフォルダを作る。同名のフォルダや写真には連番が付く。`--dest` と `--zip` は端末で指定するパスで、親フォルダが必要。同名の出力やリンクは拒む。
- `--size` の既定は `original`。`thumb` は保存済みの縮小版を使う。ドライブの元画像は元サイズの書き出しを頼んだときだけ取り、一覧の版を確認してから成果物として保存する。Picker の写真は常に長辺 512 以下の縮小版になり、一覧に「Google フォトで開く」リンクが入る。
- `--naming` の既定は `original`。`date` は撮影日時と連番を使い、撮影日時が無い場合は `undated` を使う。既定では写真の ID・場所・撮影日・検索情報などを `manifest.csv` と `manifest.json` に書く。`--no-manifest` で省略できる。
- `export_max_items` の既定は 1,000 枚、`export_max_bytes` の既定は写真データ 20,000,000,000 バイト。フォルダへの書き出しは、取得できなかった写真と理由を結果に含める。ZIP は途中で失敗したら転送を中断する。
- `serve` に接続できる場合は API を利用する。接続先を確認できない場合は手元の索引から同じ処理を実行する。

HTTP では JSON を `POST /api/export` に送ると設定先のフォルダ・枚数・スキップ理由を返す。`POST /api/export.zip` は同じ JSON を受け、ZIP を分割して返す。どちらも画面と同じ Origin かローカル API の鍵が必要。

```json
{"ids":["drive:abc"],"name":"夕方の海","size":"original","naming":"date","manifest":true,
 "context":{"query":"夕方の海","model":"clipstral","drive:abc":{"score":0.87}}}
```

`context` は省略できる。検索文・モデル・点数は全体に指定でき、写真 ID ごとに上書きできる。画面では、選択トレイの「書き出す」から同じ書き出しができる。

### Claude Code から使う

索引を作ってから、Claude Code に標準入出力の MCP サーバーを登録する。設定ファイルを省略すると `photosearch` の標準の設定を使う。

```sh
claude mcp add photosearch -- uv run --directory '<clone した場所>' photosearch mcp --config '<設定ファイル>'
```

Claude Desktop などで JSON を使う場合は次のように設定する。パスは自分の PC のものに替える。

```json
{
  "mcpServers": {
    "photosearch": {
      "command": "uv",
      "args": ["run", "--directory", "/path/to/photo-search", "photosearch", "mcp", "--config", "/path/to/config.toml"]
    }
  }
}
```

| 道具 | できること |
| --- | --- |
| `search_photos(query, model?, top?, source?, date_from?, date_to?, folder?)` | 文で検索。公開 ID・撮影日・入口・点数・相対パスまたはリンクを返す。既定は 20 件。入口・撮影日で絞った写真から上位を選ぶ |
| `similar_photos(photo_id, model?, top?)` | 同じ世代の埋め込みで似た写真を探す。既定は 20 件 |
| `view_photos(photo_ids)` | 保存済みの縮小版を 1 回に 8 枚まで表示。長辺は最大 512 ピクセル |
| `export_photos(photo_ids, name, size?, naming?)` | `export_dir` の下にフォルダを作り、パス・枚数・スキップ理由を返す。サイズは `original`（既定）・`thumb`、名前は `original`（既定）・`date` |
| `index_status()` | 索引の枚数、モデル名・世代・枚数・選び直し待ち、更新中かを確認 |

**`view_photos` を使うと縮小版の画像が AI の提供元（Claude では Anthropic）に送られる。** 既定では無効で、設定の `mcp_allow_view = true` で有効にできる。`search_photos` の応答に画像は含まれない。

書き出しの枚数上限は `mcp_export_max_items`（既定 200）と `export_max_items` の小さい方。容量は `export_max_bytes` が上限。同じ作業フォルダで `serve` が動いていれば処理を任せる。設定を変えた場合は、MCP と `serve` を同じ設定で起動し直す。

Claude への頼み方の例は「上高地の山の写真を 10 枚探して、export_photos で『上高地』フォルダに書き出して」。

### Google ドライブの写真を使う

1. Google Cloud コンソールでプロジェクトを作り、Google Drive API を有効にする。
2. OAuth の同意画面を設定し、テストユーザーに使う Google アカウントを追加する。
3. OAuth クライアントを「デスクトップ アプリ」として作り、JSON をダウンロードする。`init` が表示した設定ファイルと同じフォルダに `client_secret.json` として保存する。別の場所を使う場合は、PoC フォルダの外に置き、下の例のようにパスを書く。
4. 設定に次の項目を書く。特定のフォルダに絞るときは、Drive のフォルダ URL の `/folders/` に続く ID を `drive_folders` に並べる。指定したフォルダの下も検索対象になる。空配列ではマイドライブの画像全体が対象になる。

```toml
drive_enabled = true
drive_folders = []
drive_client_secret = ""
drive_token = "drive-token.json"
drive_thumb_edge = 512
drive_concurrency = 4
```

たとえば `drive_client_secret = "~/PhotoSearchConfig/client_secret.json"` とすると、そのファイルを使う。`drive_token` の相対パスは作業フォルダからの位置で、ログインが作業フォルダ内に保存する。

5. `uv run photosearch drive login` を実行し、開いたブラウザーで読み取り専用のアクセスを許可する。別の設定ファイルを使うときは `drive login --config <ファイル>` と指定する。
6. `uv run photosearch index` または `serve` を実行する。Drive の検索結果の「ドライブで開く」は Google ドライブで写真を開く。カードの拡大表示には PC に保存した縮小版を使う。

PC に残る写真データは、検索用の埋め込みと小さい表示用の縮小版（長辺は既定 512）だけ。更新用のメタデータと認証トークンも保存する。元の写真は Drive に置いたままで、縮小版が小さすぎるか読み込めない場合に取得した元の写真もメモリ内で縮める。`drive logout` は作業フォルダの認証トークンを削除する。索引と縮小版は引き続き使える。

### Google フォトの写真を使う

1. Google Cloud コンソールで **Google Photos Picker API** を有効にする。Photos Library API と Ambient API はこの機能では使わない。
2. OAuth の同意画面に `https://www.googleapis.com/auth/photospicker.mediaitems.readonly` を追加する。テスト運用の場合は、使う Google アカウントをテストユーザーに追加する。
3. OAuth クライアントは「デスクトップ アプリ」で作る。Drive と同じクライアントも指定できる。JSON は PoC の外に保存し、設定に次の項目を書く。`photos_client_secret` が空なら `drive_client_secret` を使い、それも空なら設定ファイルと同じフォルダの `client_secret.json` を使う。

```toml
photos_enabled = true
photos_client_secret = ""
photos_token = "photos-token.json"
photos_thumb_edge = 512
photos_concurrency = 4
```

4. `uv run photosearch photos login` を実行し、ブラウザーで Picker の権限を許可する。Picker のトークンは作業フォルダに所有者だけが読める権限で保存する。`photos logout` で削除できる。
5. `serve` の検索画面で「Google フォトから選ぶ」を押すか、`uv run photosearch photos pick` を実行する。開いた Google フォトの画面で写真を選び、選択を確定する。

検索に加わるのは利用者が選んだ写真だけで、ライブラリ全体の読み取りはできない。元の写真は PC に残らず、検索用の埋め込み・表示用の縮小版（長辺は既定 512）・選択の記録を作業フォルダに保存する。動画は飛ばす。同じ写真を再選択しても索引で重複しない。モデルを追加するなどして埋め込みが必要になったときは、該当する写真を Google フォトからもう一度選ぶ。

`photos list` で選択記録の件数を確認できる。検索結果の「索引から外す」、`photos remove <id>…`、または `photos remove --all` で選択記録・索引・縮小版を削除できる。Google フォト上の写真はそのまま残る。

### PyTorch の CPU 版・CUDA 版

macOS は `uv sync --frozen` でインストールし、`device = "auto"` または `"cpu"` を指定する。Windows・Linux で CPU 専用 wheel を使う場合、同期後に PyTorch 公式の CPU インデックスから torch と torchvision を揃える。以下の版はこのリポジトリの `uv.lock` に合わせている。

```sh
uv pip install --reinstall-package torch --reinstall-package torchvision --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0" "torchvision==0.29.2"
```

Windows・Linux で NVIDIA GPU を使う場合は、ドライバーに対応する CUDA wheel のインデックス URL を [PyTorch のインストール案内](https://pytorch.org/get-started/locally/) で確認し、上の `--index-url` を差し替える。同じ Python と OS 向けに torch と torchvision の組み合わせが配布されていることを確認する。`device = "cuda"` は CUDA が使えない場合にエラーにする。wheel を入れ替えた後は `uv run --no-sync` で動かす。

## 評価

1. ブラウザで `/?eval=1` を開くか、設定で `evaluation = true` にする。検索結果の「正解にする」で選ぶと、同じ写真の正解は両モデルで共有される。「文を一覧に追加」で検索文も保存できる。`queries.txt` を手で用意する場合は作業フォルダに 1 行 1 文で書く。
2. 比較用に両モデルの索引を新規作成する場合は、`enabled_models = ["clipstral", "gemma"]` を設定し、同じ写真フォルダと作業フォルダで `uv run photosearch index` を実行する。CLI からの検索、計測、比較画像の生成にも同じ作業フォルダを指定する。

```sh
uv run photosearch search "夕方の海" --model gemma --top 10 --work-dir "作業フォルダ"
uv run --no-sync python eval/measure.py --work-dir "作業フォルダ"
uv run --no-sync python eval/compare_figure.py "あざらし" --top 10 --work-dir "作業フォルダ"
uv run --no-sync python eval/compare_figure.py --all --work-dir "作業フォルダ"
```

`eval/measure.py` は 1 位率・5 位以内率・MRR などをランダム順の期待値と比較し、`results/measure_<YYYY-MM-DD>.json` に保存する。索引に含まれる正解が 0 枚の文は外れとして数える。比較画像は作業フォルダの `figures/` に出る。正解は緑枠、外れは灰色枠で、`--no-marks` で枠を消せる。ぼかす範囲は作業フォルダの `blur.json` に、元の写真パスから `[左, 上, 右, 下]` の割合への対応として記録する。

表示用の長辺 1024 の縮小版と正解ラベルが揃ったら、`index` や `serve` を止めてから縮小サイズによる精度差を計測できる。

```sh
uv run --no-sync python eval/measure_resize.py --work-dir "~/PhotoSearchData" --output-work-dir "~/PhotoSearchResize" --model clipstral --edges 512 256 --device mps
```

同じ画像とラベルを使い、長辺 1024・512・256 で埋め込みを作る。計測用索引は新しい出力用作業フォルダに、写真パスを含まない指標は `results/resize_<YYYY-MM-DD>.json` に保存する。

## モデルとライセンス

| モデル | 提供元 | ライセンス | 備考 |
|---|---|---|---|
| Clipstral（`mistralai/Mistral-Multimodal-Embed-1B`） | Mistral AI | Apache-2.0 | 標準。読み込みにモデル側のコード（`trust_remote_code`）を使う |
| EmbeddingGemma 2（`google/embeddinggemma-2`） | Google | Apache-2.0 | 検索文に `SearchQuery` の prompt を付ける |

モデルの重みはこのリポジトリに入っていない。初回に `--download-model` で Hugging Face から取得する（2026-12-10 にモデルカードで確かめたライセンス）。

## ライセンス

コードは MIT（`LICENSE`）。
