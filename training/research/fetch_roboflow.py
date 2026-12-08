"""从 Roboflow 下载数据集导出包（YOLOv8 格式），用于跨域评估。

网页端 universe.roboflow.com 在本机常被 Cloudflare 拦截（403），
因此这里直接走 api.roboflow.com，只需一个 API key。

用法：
    # key 从文件读取（推荐，避免出现在命令行历史里）
    python training/research/fetch_roboflow.py --key-file _rf_key.txt ^
        --workspace home-gpd4c --project tea-leaf-jhtel --format yolov8 ^
        --out-zip data/external/tea_leaf_home.zip

    # 只列版本、不下载
    python training/research/fetch_roboflow.py --key-file _rf_key.txt ^
        --workspace home-gpd4c --project tea-leaf-jhtel --list

说明：
- 不传 --version 时默认取最新版本；
- 导出包由 Roboflow 服务端生成，首次可能要等几十秒；
- 下载完成后可用 Get-FileHash / sha256sum 校验，再解压到 data/external/。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://api.roboflow.com"
UA = "tea-action-research/1.0"


def _get(url: str, timeout: int = 120) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _key(args: argparse.Namespace) -> str:
    if args.key_file:
        path = Path(args.key_file)
        if not path.is_file():
            sys.exit(f"[错误] 找不到 key 文件：{path}")
        key = path.read_text(encoding="utf-8").strip()
    else:
        import os
        key = (os.getenv("ROBOFLOW_API_KEY") or "").strip()
    if not key:
        sys.exit("[错误] 未提供 API key：用 --key-file 或设置环境变量 ROBOFLOW_API_KEY")
    return key


def list_versions(workspace: str, project: str, key: str) -> list[dict]:
    url = f"{API}/{workspace}/{project}?api_key={urllib.parse.quote(key)}"
    meta = _get(url)
    if "error" in meta:
        sys.exit(f"[错误] Roboflow 返回：{meta['error']}")
    versions = meta.get("versions") or []
    return sorted(versions, key=lambda v: v.get("id", 0), reverse=True)


def resolve_latest(workspace: str, project: str, key: str) -> int:
    versions = list_versions(workspace, project, key)
    if not versions:
        sys.exit("[错误] 该项目没有可用版本")
    return int(versions[0]["id"])


def request_export(workspace: str, project: str, version: int, fmt: str, key: str) -> str:
    """请求导出并返回 zip 下载链接（服务端生成可能较慢，做有限重试）。"""
    url = (f"{API}/{workspace}/{project}/{version}/{fmt}"
           f"?api_key={urllib.parse.quote(key)}&nocache=true")
    for attempt in range(1, 6):
        data = _get(url, timeout=180)
        if "error" in data:
            sys.exit(f"[错误] 导出失败：{data['error']}")
        link = (data.get("export") or {}).get("link")
        if link:
            return link
        print(f"[等待] 服务端仍在生成导出包（第 {attempt} 次），10 秒后重试…")
        time.sleep(10)
    sys.exit("[错误] 导出链接超时未返回，请稍后重试或改用网页下载")


def download(url: str, out_zip: Path) -> None:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=600) as resp, open(out_zip, "wb") as f:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r[下载] {done / 1048576:.1f} / {total / 1048576:.1f} MB", end="")
    print(f"\n[完成] {out_zip}（{out_zip.stat().st_size / 1048576:.1f} MB）")


def main() -> None:
    ap = argparse.ArgumentParser(description="从 Roboflow 下载 YOLO 格式数据集导出包")
    ap.add_argument("--key-file", default=None, help="存放 API key 的文本文件（单行）")
    ap.add_argument("--workspace", required=True, help="工作区 id，如 home-gpd4c")
    ap.add_argument("--project", required=True, help="项目 id，如 tea-leaf-jhtel")
    ap.add_argument("--version", type=int, default=None, help="版本号，默认最新")
    ap.add_argument("--format", default="yolov8", help="导出格式，默认 yolov8")
    ap.add_argument("--out-zip", default="data/external/dataset.zip", help="保存路径")
    ap.add_argument("--list", action="store_true", help="只列出版本信息，不下载")
    args = ap.parse_args()

    key = _key(args)

    if args.list:
        versions = list_versions(args.workspace, args.project, key)
        if not versions:
            sys.exit("[信息] 没有可用版本")
        print(f"{'version':>8}  {'images':>7}  {'classes':>7}  images/")
        for v in versions:
            print(f"{v.get('id', '?'):>8}  {v.get('images', '?'):>7}  "
                  f"{v.get('classes', '?'):>7}  {v.get('images', '?')}")
        return

    version = args.version or resolve_latest(args.workspace, args.project, key)
    print(f"[信息] 使用 {args.workspace}/{args.project} 版本 {version}，格式 {args.format}")
    link = request_export(args.workspace, args.project, version, args.format, key)
    download(link, Path(args.out_zip))


if __name__ == "__main__":
    try:
        main()
    except urllib.error.HTTPError as e:
        sys.exit(f"[错误] HTTP {e.code}：{e.reason}（key 无效或无权访问该项目）")
    except urllib.error.URLError as e:
        sys.exit(f"[错误] 网络不可达：{e.reason}")
