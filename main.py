from browser_use import Agent, ChatOpenAI, BrowserSession
import asyncio
import logging
import time

# ロガーの設定
logger = logging.getLogger('ExperimentLogger')
logger.setLevel(logging.INFO)
handler = logging.FileHandler('experiment.log')
handler.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s - %(message)s')
handler.setFormatter(formatter)
logger.addHandler(handler)

async def run_single_experiment(llm, num_titles, attempt_num):
    """1回の実験を実行し、結果をログに記録する"""
    print(f"--- Running experiment: {num_titles} titles, attempt {attempt_num}/3 ---")

    browser_session = BrowserSession(
        headless=False,  # ブラウザウィンドウを表示
        window_size={"width": 1280, "height": 1024},  # ウィンドウサイズ
        viewport={"width": 1248, "height": 895},     # 表示領域サイズ
    )

    task = f"Googleで「しぐれうい」を検索して、検索結果の1ページ目に表示されているサイトのタイトルを{num_titles}個教えてください。"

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

    # 結果をロギング
    log_message = (
        f"Titles: {num_titles}, Attempt: {attempt_num}, "
        f"ExecutionTime: {execution_time:.2f}s, "
        f"FinalResult: {final_result_text}"
    )
    logger.info(log_message)
    print(log_message)

    # 各実行の後に空行をログに書き込む
    logger.info("")

async def example():
    llm = ChatOpenAI(
        model="unsloth/gpt-oss-20b-GGUF:Q4_K_XL",
        #model="mi25/Qwen3-VL-30B-A3B-Instruct",
        api_key="dummy",
        base_url="http://mi25.lan:8000/v1",
        timeout=300
    )

    for num_titles in range(1, 11):  # 1から10までタイトル数を増やす
        for i in range(3):  # 各タイトル数で3回実行
            await run_single_experiment(llm, num_titles, i + 1)

if __name__ == "__main__":
    asyncio.run(example())
