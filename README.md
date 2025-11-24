# try-browser-use

## 実行

```sh
uv run main.py
```

```sh
BROWSER_USE_LOGGING_LEVEL=debug uv run main.py
```

```sh
script -c "BROWSER_USE_LOGGING_LEVEL=debug uv run main.py" output_$(date +"%Y-%m-%dT%H:%M:%S%:z").log
```

## ログを見る

```sh
less -NR output_2025-11-23T20\:02\:21+09\:00.log
```

```sh
tail -n +1 -f $(find log/ | sort | tail -n 1)
```
