import datetime
from browser_use import Agent, ChatOpenAI, BrowserSession
import asyncio
import time
import sys
import httpx

TASK = f"Googleで「しぐれうい」を検索して、検索結果の1ページ目に表示されているサイトのタイトルとURLの組を{{num_titles}}個教えてください。"
#MAX_TITLES = 10
MAX_TITLES = 2
#ATTEMPTS_PER_TITLE_COUNT = 3
ATTEMPTS_PER_TITLE_COUNT = 1

PROCESS_START_TIME_STR = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
GLOBAL_LOG_FILENAME = f"experiment_{PROCESS_START_TIME_STR}.log"
GLOBAL_LOG_PATH = f"log/{GLOBAL_LOG_FILENAME}"
#TASK = f"Googleで「しぐれうい」を検索して、検索結果の1ページ目に表示されているサイトのタイトルとURLの組を{num_titles}個教えてください。"

# Create an empty log file immediately
with open(GLOBAL_LOG_PATH, "w", encoding="utf-8") as f:
    f.write(GLOBAL_LOG_FILENAME + "\n\n")
    f.write("Task:\n" + TASK + "\n\n")


async def run_single_experiment(llm, num_titles, attempt_num):
    """1回の実験を実行し、結果をログに記録する"""
    #print(f"--- Running experiment: {num_titles} titles, attempt {attempt_num}/3 ---")
    print(f"--- Running experiment: {num_titles} titles, attempt {attempt_num}/{ATTEMPTS_PER_TITLE_COUNT} ---")

    #task = f"Googleで「しぐれうい」を検索して、検索結果の1ページ目に表示されているサイトのタイトルを{num_titles}個教えてください。"
    task = f"Googleで「しぐれうい」を検索して、検索結果の1ページ目に表示されているサイトのタイトルとURLの組を{num_titles}個教えてください。"


    print("Restarting Chromium...")
    try:
        async with httpx.AsyncClient() as client:
            response = await client.post("http://localhost:9224/restart-chromium", timeout=10)
            response.raise_for_status()
            print(f"Chromium restart initiated: {response.json()}")
    except httpx.RequestError as e:
        print(f"Error restarting Chromium: {e}")
    except httpx.HTTPStatusError as e:
        print(f"Error restarting Chromium: {e.response.status_code} - {e.response.text}")

    browser_session = BrowserSession(
        headless=False,  # ブラウザウィンドウを表示
        window_size={"width": 1280, "height": 1024},  # ウィンドウサイズ
        viewport={"width": 1248, "height": 895},     # 表示領域サイズ
        cdp_url="http://localhost:9222"
    )

    agent = Agent(
        task=task,
        llm=llm,
        llm_timeout=300,
        step_timeout=600,
        browser_session=browser_session
    )

    start_time = time.time()
    history = await agent.run()
    end_time = time.time()
    execution_time = end_time - start_time

    # 最終結果の文字列を抽出
    final_result_text = "N/A" # デフォルト値
    if history:
        # エラーを捕捉せずに final_result() メソッドを直接呼び出す
        final_result_text = history.final_result()

    # 結果をファイルに書き込む
    timestamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S,%f')[:-3]

    log_content = f"""------------------------------
Titles: {num_titles}, Attempt: {attempt_num}
{timestamp}
ExecutionTime: {execution_time:.2f}s

{final_result_text}


"""

    with open(GLOBAL_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(log_content)

    print("\n")

async def example():
    llm = ChatOpenAI(
        model="unsloth/gpt-oss-20b-GGUF:Q4_K_XL",
        #model="mi25/Qwen3-VL-30B-A3B-Instruct",
        api_key="dummy",
        base_url="http://mi25.lan:8000/v1",
        timeout=300
    )

    for num_titles in range(1, MAX_TITLES + 1):  # 1からMAX_TITLESまでタイトル数を増やす
        for i in range(ATTEMPTS_PER_TITLE_COUNT):  # 各タイトル数でATTEMPTS_PER_TITLE_COUNT回実行
            await run_single_experiment(llm, num_titles, i + 1)

if __name__ == "__main__":
    asyncio.run(example())
