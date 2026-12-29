"""Official verbatim LongMemEval QA judge module (`xiaowu0162/LongMemEval`).

Implements the EXACT verbatim `get_anscheck_prompt` from:
  https://raw.githubusercontent.com/xiaowu0162/LongMemEval/main/src/evaluation/evaluate_qa.py
and evaluates responses with `gpt-4o-2024-08-06` (`temperature=0.0`, `max_tokens=16`,
verdict = `"yes" in response.lower()`).

Also provides a thread-safe OpenAI-compatible client with conservative USD budget guarding
and zero secret logging.
"""
import json
import os
import threading
import time
import urllib.error
import urllib.request

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(SCRIPT_DIR, ".env.cloud.local")
OFFICIAL_JUDGE_MODEL = "gpt-4o-2024-08-06"

# Pricing per 1M tokens: (input_usd, output_usd)
# Conservative (non-cached) pricing for budget safety.
MODEL_PRICING = {
    "gpt-4o-2024-08-06": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-5.4-mini": (0.75, 4.50),
    "gpt-5.4": (2.50, 15.00),
    "gpt-5.5": (3.00, 18.00),
}


def load_cloud_env(env_path: str = ENV_PATH) -> dict:
    """Read CLOUD_BASE_URL, CLOUD_MODEL, CLOUD_API_KEY strictly from `.env.cloud.local`."""
    env = {}
    with open(env_path, encoding="utf-8-sig") as f:
        for ln in f:
            ln = ln.strip()
            if ln and not ln.startswith("#") and "=" in ln:
                k, v = ln.split("=", 1)
                env[k.strip()] = v.strip()
    if not env.get("CLOUD_API_KEY"):
        raise RuntimeError("Missing CLOUD_API_KEY in .env.cloud.local")
    if not env.get("CLOUD_BASE_URL"):
        raise RuntimeError("Missing CLOUD_BASE_URL in .env.cloud.local")
    return env


def get_anscheck_prompt(task, question, answer, response, abstention=False):
    """EXACT verbatim prompt function from xiaowu0162/LongMemEval/src/evaluation/evaluate_qa.py."""
    if not abstention:
        if task in ['single-session-user', 'single-session-assistant', 'multi-session']:
            template = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            prompt = template.format(question, answer, response)
        elif task == 'temporal-reasoning':
            template = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. In addition, do not penalize off-by-one errors for the number of days. If the question asks for the number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), the model's response is still correct. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            prompt = template.format(question, answer, response)
        elif task == 'knowledge-update':
            template = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response contains some previous information along with an updated answer, the response should be considered as correct as long as the updated answer is the required answer.\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            prompt = template.format(question, answer, response)
        elif task == 'single-session-preference':
            template = "I will give you a question, a rubric for desired personalized response, and a response from a model. Please answer yes if the response satisfies the desired response. Otherwise, answer no. The model does not need to reflect all the points in the rubric. The response is correct as long as it recalls and utilizes the user's personal information correctly.\n\nQuestion: {}\n\nRubric: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            prompt = template.format(question, answer, response)
        else:
            raise NotImplementedError(f"Unsupported LongMemEval task type: {task}")
    else:
        template = "I will give you an unanswerable question, an explanation, and a response from a model. Please answer yes if the model correctly identifies the question as unanswerable. The model could say that the information is incomplete, or some other information is given but the asked information is not.\n\nQuestion: {}\n\nExplanation: {}\n\nModel Response: {}\n\nDoes the model correctly identify the question as unanswerable? Answer yes or no only."
        prompt = template.format(question, answer, response)
    return prompt


def pricing_for_model(model: str) -> tuple:
    if model in MODEL_PRICING:
        return MODEL_PRICING[model]
    for prefix in sorted(MODEL_PRICING.keys(), key=len, reverse=True):
        if model.startswith(prefix):
            return MODEL_PRICING[prefix]
    return (3.00, 18.00)


def estimate_usage_usd(usage_by_model: dict, account_cache_discount: bool = False) -> float:
    total = 0.0
    for model, u in (usage_by_model or {}).items():
        pin, pout = pricing_for_model(model)
        prompt_tok = int(u.get("prompt", 0))
        cached_tok = int(u.get("cached", 0))
        comp_tok = int(u.get("completion", 0))
        if account_cache_discount and cached_tok > 0:
            uncached_tok = max(0, prompt_tok - cached_tok)
            # Conservative cache discount (50% of input price for gpt-4o / 50% estimate)
            in_cost = (uncached_tok / 1_000_000.0) * pin + (cached_tok / 1_000_000.0) * (pin * 0.5)
        else:
            in_cost = (prompt_tok / 1_000_000.0) * pin
        out_cost = (comp_tok / 1_000_000.0) * pout
        total += in_cost + out_cost
    return round(total, 6)


class BudgetExceededError(RuntimeError):
    pass


class ThreadSafeCloudClient:
    """Thread-safe OpenAI-compatible Chat Completions client with strict budget guard."""

    def __init__(self, base_url: str, api_key: str, max_usd: float = 12.50, initial_usage: dict = None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self._api_key = api_key
        self.max_usd = float(max_usd)
        self._lock = threading.Lock()
        self.usage_by_model = {}
        if initial_usage:
            for m, u in initial_usage.items():
                self.usage_by_model[m] = {
                    "prompt": int(u.get("prompt", 0)),
                    "cached": int(u.get("cached", 0)),
                    "completion": int(u.get("completion", 0)),
                    "reasoning": int(u.get("reasoning", 0)),
                    "calls": int(u.get("calls", 0)),
                }

    def snapshot_usage(self) -> dict:
        with self._lock:
            return {m: dict(u) for m, u in self.usage_by_model.items()}

    def est_usd(self, account_cache_discount: bool = False) -> float:
        with self._lock:
            return estimate_usage_usd(self.usage_by_model, account_cache_discount=account_cache_discount)

    def check_budget(self):
        cur = self.est_usd(account_cache_discount=False)
        if cur >= self.max_usd:
            raise BudgetExceededError(f"Budget guard reached: ${cur:.4f} >= ${self.max_usd:.2f}")

    def chat_with_usage(
        self,
        model: str,
        messages: list,
        max_tokens: int = 400,
        temperature=None,
        tools: list = None,
        use_legacy_max_tokens: bool = False,
        timeout: int = 120,
    ) -> tuple:
        """Returns (message_dict, usage_dict_for_call)."""
        self.check_budget()

        body = {
            "model": model,
            "messages": messages,
        }
        if use_legacy_max_tokens:
            body["max_tokens"] = max_tokens
        else:
            body["max_completion_tokens"] = max_tokens

        if temperature is not None:
            body["temperature"] = temperature
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"

        data = json.dumps(body).encode("utf-8")
        last_err = None
        for attempt in range(6):
            self.check_budget()
            req = urllib.request.Request(
                self.url,
                data=data,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    obj = json.loads(resp.read().decode("utf-8"))
                u = obj.get("usage") or {}
                p_tok = int(u.get("prompt_tokens", 0))
                c_tok = int(u.get("completion_tokens", 0))
                p_det = u.get("prompt_tokens_details") or {}
                c_det = u.get("completion_tokens_details") or {}
                cached_tok = int(p_det.get("cached_tokens", 0))
                reas_tok = int(c_det.get("reasoning_tokens", 0))

                call_usage = {
                    "model": model,
                    "prompt": p_tok,
                    "cached": cached_tok,
                    "completion": c_tok,
                    "reasoning": reas_tok,
                    "calls": 1,
                }
                with self._lock:
                    rec = self.usage_by_model.setdefault(
                        model,
                        {"prompt": 0, "cached": 0, "completion": 0, "reasoning": 0, "calls": 0},
                    )
                    rec["prompt"] += p_tok
                    rec["cached"] += cached_tok
                    rec["completion"] += c_tok
                    rec["reasoning"] += reas_tok
                    rec["calls"] += 1

                msg = obj["choices"][0]["message"]
                return msg, call_usage
            except urllib.error.HTTPError as e:
                code = e.code
                retry_after = None
                try:
                    ra = e.headers.get("Retry-After")
                    if ra:
                        retry_after = float(ra)
                except Exception:
                    pass
                err_body = ""
                try:
                    err_body = e.read().decode("utf-8", errors="replace")[:300]
                except Exception:
                    pass
                last_err = RuntimeError(f"HTTP {code} from cloud API ({model}): {err_body}")
                if code in (400, 401, 403, 404):
                    raise last_err
                sleep_s = retry_after if (retry_after is not None and retry_after <= 60) else min(30.0, 2.0 * (2 ** attempt))
                time.sleep(sleep_s)
            except Exception as e:
                last_err = e
                if attempt == 5:
                    raise
                time.sleep(min(30.0, 2.0 * (attempt + 1)))
        raise last_err


def judge_official(
    client: ThreadSafeCloudClient,
    task: str,
    question: str,
    answer: str,
    response: str,
    abstention: bool = False,
    judge_model: str = OFFICIAL_JUDGE_MODEL,
) -> dict:
    """Run exact official LongMemEval judge call (`gpt-4o-2024-08-06`, temp=0.0, max_tokens=16)."""
    prompt = get_anscheck_prompt(task, question, answer, response, abstention=abstention)
    msg, call_usage = client.chat_with_usage(
        model=judge_model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=16,
        temperature=0.0,
        use_legacy_max_tokens=True,
        timeout=90,
    )
    raw = (msg.get("content") or "").strip()
    label = "yes" in raw.lower()
    return {
        "label": label,
        "raw": raw,
        "model": judge_model,
        "usage": call_usage,
    }
