#!/usr/bin/env python3
"""
Показать, что уже насчитал tg_transcribe, не мешая работающему прогону.

Кэш дописывается каждые 20 файлов, так что картинка почти актуальная.

    python peek_cache.py "путь\\к\\ChatExport"           # сводка
    python peek_cache.py "путь\\к\\ChatExport" --last 5   # 5 последних расшифровок
    python peek_cache.py "путь\\к\\ChatExport" --full     # все целиком
"""

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("chat_dir")
    ap.add_argument("--last", type=int, default=3, help="сколько расшифровок показать")
    ap.add_argument("--full", action="store_true", help="показать все")
    args = ap.parse_args()

    cache = Path(args.chat_dir).expanduser() / ".transcribe_cache.json"
    if not cache.exists():
        sys.exit(f"Кэш не найден: {cache}")

    data = json.loads(cache.read_text(encoding="utf-8"))
    texts = [v for v in data.values() if v and v.strip()]
    empty = len(data) - len(texts)
    lengths = sorted(len(t) for t in texts)

    print(f"Записей в кэше     : {len(data)}")
    print(f"С распознанной речью: {len(texts)}")
    print(f"Пустых (тишина)     : {empty}")
    if lengths:
        print(f"Длина расшифровки   : медиана {lengths[len(lengths) // 2]}, "
              f"максимум {lengths[-1]} символов")
        print(f"Всего текста        : {sum(lengths):,} символов".replace(",", " "))

    show = texts if args.full else texts[-args.last:]
    if show:
        print("\n── Последние расшифровки целиком ──")
        for t in show:
            print(f"\n{t}")


if __name__ == "__main__":
    main()