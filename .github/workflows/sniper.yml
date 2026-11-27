import sys

sys.stdout.reconfigure(line_buffering=True)

import hashlib
import html
import json
import os
import re
import time
from datetime import datetime, timezone

import feedparser
import requests
from bs4 import BeautifulSoup
from curl_cffi import requests as cffi_requests
from google import genai

# ==============================================================================
# 1. Runtime Configuration & Strict TEST_MODE Guard
# ==============================================================================
START_TIME = time.monotonic()
MAX_RUNTIME_SECONDS = 480
SEEN_FILE = "seen_jobs.json"
MAX_SEEN_IDS = 1500

MIN_BUDGET_USD = 30
MIN_HOURLY_USD = 10
MAX_BIDS = 15
MAX_JOB_AGE_MINUTES = 45
MIN_SCORE_TO_NOTIFY = 7
GOLD_SCORE_THRESHOLD = 9
MAX_BATCH_SIZE = 10
MAX_ALERTS_PER_RUN = 5

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
DISCORD_WEBHOOK_GOLD = os.getenv("DISCORD_WEBHOOK_GOLD", "").strip()
DISCORD_WEBHOOK_NORMAL = os.getenv("DISCORD_WEBHOOK_NORMAL", "").strip()

GITHUB_EVENT_NAME = os.getenv("GITHUB_EVENT_NAME", "").strip().lower()
INPUT_TEST_MODE = os.getenv("INPUT_TEST_MODE", "").strip().lower()
RAW_TEST_MODE = os.getenv("TEST_MODE", "").strip().lower()

if GITHUB_EVENT_NAME == "schedule":
    TEST_MODE = False
elif GITHUB_EVENT_NAME == "workflow_dispatch":
    TEST_MODE = INPUT_TEST_MODE == "true"
else:
    TEST_MODE = RAW_TEST_MODE == "true"

# ==============================================================================
# 2. Target Niches, Keyword Filters & Freelancer Profile
# ==============================================================================
FREELANCER_PROFILE = (
    "Industrial Engineer & Automation Specialist with deep expertise in: "
    "1) Excel VBA & Macros Automation, "
    "2) Power BI & Interactive Data Dashboards (DAX, Power Query, KPI tracking), "
    "3) Python Automation & Scripting (APIs, workflows, reporting), "
    "4) Web Scraping & Data Cleaning (BeautifulSoup, Playwright, Pandas, ETL)."
)

NICHE_KEYWORDS = [
    "excel", "vba", "macro", "macros", "spreadsheet", "google sheet", "apps script",
    "power bi", "powerbi", "dax", "power query", "dashboard", "kpi", "data visual",
    "python", "automation", "automate", "scripting", "script", "bot", "workflow",
    "scraping", "scraper", "web scrape", "crawler", "beautifulsoup", "selenium",
    "playwright", "data clean", "data extraction", "pandas", "etl", "csv", "json",
    "api integration", "inventory", "erp", "report automation",
    "إكسل", "اكسل", "ماكرو", "باور بي", "بايثون", "أتمتة", "اتمتة", "أتمته",
    "سكربت", "كشط", "سحب بيانات", "استخراج بيانات", "تنظيف بيانات", "تحليل بيانات",
    "لوحة تحكم", "داشبورد", "جرد", "مخزون", "تقارير تفاعلية", "جداول بيانات",
]

STRONG_NICHE_KEYWORDS = [
    "vba", "macro", "power bi", "powerbi", "dax", "python", "scraping", "scraper",
    "automation", "automate", "pandas", "playwright", "selenium", "data clean",
    "بايثون", "ماكرو", "أتمتة", "اتمتة", "باور بي", "كشط", "سحب بيانات", "إكسل", "اكسل",
]

JUNK_KEYWORDS = [
    "wordpress theme", "logo design", "video editing", "video editor", "adult",
    "crypto scam", "photoshop", "illustrator", "after effects", "premiere pro",
    "tiktok edit", "instagram reel", "voice over", "homework", "assignment",
    "essay writing", "thesis", "3d character", "unity game", "unreal engine",
    "interior design", "shopify theme", "nft mint", "forex signal", "betting",
    "تصميم شعار", "مونتاج", "فوتوشوب", "تعليق صوتي", "كتابة مقالات", "حل واجب",
    "بحث جامعي", "تصميم بوستات", "ووردبريس",
]

# ==============================================================================
# 3. Dynamic Gemini Model Discovery, Priorities & DEAD_MODELS
# ==============================================================================
EXCLUDED_PATTERNS = (
    "gemini-1.",
    "gemini-2.",
    "embedding",
    "imagen",
    "veo",
    "aqa",
    "tts",
    "audio",
    "robotics",
    "computer-use",
    "learnlm",
)

LIGHT_PRIORITY = [
    "gemini-4-hydrogen",
    "hydrogen",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "flash",
]

HEAVY_PRIORITY = [
    "gemini-4-neon",
    "neon",
    "gemini-4-carbon",
    "carbon",
    "gemini-4-argon",
    "argon",
    "gemini-4-pro",
    "gemini-3.8-pro",
    "gemini-3.7-pro",
    "pro",
    "gemini-4-hydrogen",
    "hydrogen",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "flash",
]

DEAD_MODELS = set()


def time_remaining() -> float:
    return MAX_RUNTIME_SECONDS - (time.monotonic() - START_TIME)


def is_time_budget_ok(min_seconds: float = 25.0) -> bool:
    remaining = time_remaining()
    if remaining < min_seconds:
        print(f"[GUARD] Runtime budget low ({remaining:.1f}s remaining). Stopping safely.")
        return False
    return True


def discover_models(client: genai.Client) -> dict:
    """Dynamically list eligible Gemini models and rank them for light & heavy tiers."""
    print("[GEMINI] Discovering eligible models dynamically via client.models.list()...")
    eligible = []
    try:
        for model in client.models.list():
            raw_name = getattr(model, "name", "") or ""
            name = raw_name.replace("models/", "").strip()
            if not name:
                continue
            low = name.lower()
            if "gemini" not in low:
                continue
            if any(pat in low for pat in EXCLUDED_PATTERNS):
                continue
            actions = (
                getattr(model, "supported_actions", None)
                or getattr(model, "supported_generation_methods", None)
                or []
            )
            if actions and not any("generatecontent" in str(a).lower() for a in actions):
                continue
            eligible.append(name)
    except Exception as exc:
        print(f"[GEMINI] Failed during client.models.list(): {exc}")

    def rank_tier(priority_list: list) -> list:
        ranked = []
        picked = set()
        for token in priority_list:
            matches = [m for m in eligible if token in m.lower() and m not in picked]
            matches.sort(key=lambda x: (len(x), x))
            for m in matches:
                ranked.append(m)
                picked.add(m)
        for m in sorted(eligible):
            if m not in picked:
                ranked.append(m)
                picked.add(m)
        return ranked

    discovered = {
        "light": rank_tier(LIGHT_PRIORITY),
        "heavy": rank_tier(HEAVY_PRIORITY),
    }
    print(f"[GEMINI] Found {len(eligible)} eligible models.")
    print(f"[GEMINI] LIGHT top-5: {discovered['light'][:5]}")
    print(f"[GEMINI] HEAVY top-5: {discovered['heavy'][:5]}")
    return discovered


def parse_json_payload(raw_text: str):
    """Extract clean JSON object or array from model text response."""
    text = (raw_text or "").strip()
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for left, right in (("[", "]"), ("{", "}")):
        i = text.find(left)
        j = text.rfind(right)
        if i != -1 and j > i:
            try:
                return json.loads(text[i : j + 1])
            except json.JSONDecodeError:
                continue
    return None


def call_gemini_json(client: genai.Client, models_map: dict, tier: str, prompt: str):
    """Call Gemini with tiered fallback, instant DEAD_MODELS for 404/429, short retry for 503."""
    candidates = models_map.get(tier, [])
    if not candidates:
        print(f"[GEMINI] No models available for tier '{tier}'.")
        return None, None

    for model_name in candidates:
        if model_name in DEAD_MODELS:
            continue
        if not is_time_budget_ok(20.0):
            return None, None

        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                raw = getattr(response, "text", "") or ""
                parsed = parse_json_payload(raw)
                if parsed is not None:
                    print(f"[GEMINI] Success ({tier}) -> {model_name}")
                    return parsed, model_name
                print(f"[GEMINI] Invalid JSON from {model_name}; switching to next model.")
                break
            except Exception as exc:
                err_low = str(exc).lower()
                if "404" in err_low or "not found" in err_low:
                    print(f"[GEMINI] 404 on {model_name} -> added to DEAD_MODELS.")
                    DEAD_MODELS.add(model_name)
                    break
                if "429" in err_low or "resource_exhausted" in err_low or "quota" in err_low:
                    print(f"[GEMINI] 429/Quota on {model_name} -> added to DEAD_MODELS immediately.")
                    DEAD_MODELS.add(model_name)
                    break
                if "503" in err_low or "unavailable" in err_low or "overloaded" in err_low:
                    if attempt < 2:
                        backoff = 3 + (attempt * 2)
                        print(f"[GEMINI] 503 overload on {model_name}; retry {attempt + 1}/2 in {backoff}s...")
                        time.sleep(backoff)
                        continue
                    print(f"[GEMINI] 503 persisted on {model_name}; switching to next model.")
                    break
                print(f"[GEMINI] Unexpected error on {model_name}: {exc}")
                break

    print(f"[GEMINI] All candidate models exhausted for tier '{tier}'.")
    return None, None


# ==============================================================================
# 4. Persistence Layer (seen_jobs.json with Rolling Cap of 1,500 IDs)
# ==============================================================================
def load_seen_ids() -> list:
    if not os.path.exists(SEEN_FILE):
        return []
    try:
        with open(SEEN_FILE, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and isinstance(data.get("seen_ids"), list):
            return [str(x) for x in data["seen_ids"]]
        if isinstance(data, list):
            return [str(x) for x in data]
        return []
    except Exception as exc:
        print(f"[STATE] Could not parse {SEEN_FILE}: {exc}")
        return []


def save_seen_ids(seen_list: list) -> None:
    deduped = list(dict.fromkeys(str(x) for x in seen_list))
    trimmed = deduped[-MAX_SEEN_IDS:]
    payload = {
        "seen_ids": trimmed,
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    with open(SEEN_FILE, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    print(f"[STATE] Saved {len(trimmed)} IDs to {SEEN_FILE} (rolling cap={MAX_SEEN_IDS}).")


# ==============================================================================
# 5. Multi-Platform Free Job Scrapers (Graceful Isolation per Source)
# ==============================================================================
def clean_html(raw_html: str) -> str:
    if not raw_html:
        return ""
    soup = BeautifulSoup(raw_html, "html.parser")
    text = soup.get_text(" ", strip=True)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def fetch_freelancer_jobs() -> list:
    """Fetch active projects from Freelancer.com public REST API (No Auth required)."""
    print("[FETCH] Querying Freelancer.com public REST API...")
    endpoint = "https://www.freelancer.com/api/projects/0.1/projects/active/"
    queries = ["python automation", "excel vba", "power bi", "web scraping"]
    headers = {"User-Agent": "Mozilla/5.0 (compatible; AIFreelanceSniper/2.0)"}
    jobs_by_id = {}
    now_ts = time.time()

    for q in queries:
        if not is_time_budget_ok(40.0):
            break
        try:
            params = {
                "query": q,
                "limit": 12,
                "compact": "false",
                "full_description": "true",
                "job_details": "true",
                "user_details": "true",
                "sort_field": "time_updated",
            }
            resp = requests.get(endpoint, params=params, headers=headers, timeout=18)
            resp.raise_for_status()
            result = resp.json().get("result", {}) or {}
            projects = result.get("projects", []) or []
            users = result.get("users", {}) or {}

            for proj in projects:
                pid = proj.get("id")
                if not pid:
                    continue
                jid = f"fl_{pid}"
                if jid in jobs_by_id:
                    continue

                title = (proj.get("title") or "").strip()
                desc = (proj.get("description") or proj.get("preview_description") or "").strip()
                seo_url = (proj.get("seo_url") or "").strip()
                url = (
                    f"https://www.freelancer.com/projects/{seo_url}"
                    if seo_url
                    else f"https://www.freelancer.com/projects/{pid}"
                )

                budget = proj.get("budget") or {}
                b_min = budget.get("minimum")
                b_max = budget.get("maximum")
                currency = (proj.get("currency") or {}).get("code", "USD")
                proj_type = (proj.get("type") or "fixed").lower()
                is_hourly = proj_type == "hourly"
                unit = "/hr" if is_hourly else ""

                if b_min is not None and b_max is not None:
                    budget_display = f"{b_min}-{b_max} {currency}{unit}"
                    budget_usd = float(b_max) if currency == "USD" else None
                elif b_min is not None:
                    budget_display = f"{b_min}+ {currency}{unit}"
                    budget_usd = float(b_min) if currency == "USD" else None
                else:
                    budget_display = "غير محددة"
                    budget_usd = None

                submitted = proj.get("time_submitted") or proj.get("submitdate")
                age_minutes = round((now_ts - float(submitted)) / 60.0, 1) if submitted else None
                bid_count = (proj.get("bid_stats") or {}).get("bid_count")
                bid_count = int(bid_count) if bid_count is not None else 0

                owner_id = str(proj.get("owner_id", ""))
                owner = users.get(owner_id, {}) if isinstance(users, dict) else {}
                payment_verified = (owner.get("status") or {}).get("payment_verified")

                skills = [s.get("name", "") for s in (proj.get("jobs") or []) if isinstance(s, dict)]
                skills_line = ", ".join([s for s in skills if s])
                full_desc = f"Skills: {skills_line}\n{desc}" if skills_line else desc

                jobs_by_id[jid] = {
                    "id": jid,
                    "source": "Freelancer.com",
                    "title": title,
                    "url": url,
                    "description": full_desc[:2400],
                    "budget_display": budget_display,
                    "budget_usd": budget_usd,
                    "is_hourly": is_hourly,
                    "bid_count": bid_count,
                    "age_minutes": age_minutes,
                    "payment_verified": payment_verified,
                    "lang": "en",
                }
        except Exception as exc:
            print(f"[FETCH] Freelancer query '{q}' warning: {exc}")

    jobs = list(jobs_by_id.values())
    print(f"[FETCH] Freelancer.com collected {len(jobs)} unique active projects.")
    return jobs


def fetch_mostaql_jobs() -> list:
    """Scrape Mostaql development & data-science categories via curl_cffi with Cloudflare skip."""
    print("[FETCH] Scraping Mostaql (مستقل) development & data-science listings...")
    urls = [
        "https://mostaql.com/projects?category=development&sort=latest",
        "https://mostaql.com/projects?category=data-science&sort=latest",
    ]
    jobs_by_id = {}

    for page_url in urls:
        if not is_time_budget_ok(40.0):
            break
        try:
            resp = cffi_requests.get(
                page_url,
                impersonate="chrome120",
                headers={"Accept-Language": "ar,en;q=0.9"},
                timeout=20,
            )
            body_low = resp.text.lower()
            if resp.status_code != 200 or "just a moment" in body_low or "cf-browser-verification" in body_low:
                print(f"[FETCH] Mostaql blocked by Cloudflare (HTTP {resp.status_code}); skipping gracefully.")
                continue

            soup = BeautifulSoup(resp.text, "html.parser")
            rows = soup.select("tr.project-row") or soup.select(".project-row, article")

            for row in rows[:20]:
                anchor = row.select_one("h2 a[href*='/project/'], a[href*='/project/']")
                if not anchor:
                    continue
                href = (anchor.get("href") or "").strip()
                if href.startswith("/"):
                    href = "https://mostaql.com" + href
                title = anchor.get_text(" ", strip=True)
                if not title or not href:
                    continue

                match_id = re.search(r"/project/(\d+)", href)
                jid = f"mq_{match_id.group(1)}" if match_id else f"mq_{hashlib.md5(href.encode()).hexdigest()[:10]}"
                if jid in jobs_by_id:
                    continue

                brief_el = row.select_one("p.project__brief, .project__brief, p")
                desc = brief_el.get_text(" ", strip=True) if brief_el else title

                budget_el = row.select_one("[data-type='budget'], .budget, span[dir='ltr']")
                budget_text = budget_el.get_text(" ", strip=True) if budget_el else "غير محددة (مستقل)"

                budget_usd = None
                nums = re.findall(r"\d+(?:,\d+)?", budget_text)
                if nums:
                    try:
                        budget_usd = float(nums[-1].replace(",", ""))
                    except ValueError:
                        budget_usd = None

                jobs_by_id[jid] = {
                    "id": jid,
                    "source": "مستقل (Mostaql)",
                    "title": title,
                    "url": href,
                    "description": desc[:2400],
                    "budget_display": budget_text,
                    "budget_usd": budget_usd,
                    "is_hourly": False,
                    "bid_count": None,
                    "age_minutes": None,
                    "payment_verified": None,
                    "lang": "ar",
                }
        except Exception as exc:
            print(f"[FETCH] Mostaql skipped gracefully ({page_url}): {exc}")

    jobs = list(jobs_by_id.values())
    print(f"[FETCH] Mostaql collected {len(jobs)} projects.")
    return jobs


def fetch_reddit_jobs() -> list:
    """Fetch [Hiring] posts from r/forhire, r/slavelabour, and r/excel via RSS."""
    print("[FETCH] Polling Reddit RSS feeds (r/forhire, r/slavelabour, r/excel)...")
    feeds = [
        ("r/forhire", "https://www.reddit.com/r/forhire/new.rss?limit=20", True),
        ("r/slavelabour", "https://www.reddit.com/r/slavelabour/new.rss?limit=20", True),
        ("r/excel", "https://www.reddit.com/r/excel/new.rss?limit=15", False),
    ]
    headers = {"User-Agent": "python:ai-freelance-sniper:v2.0 (RSS monitor by freelance-sniper)"}
    jobs_by_id = {}

    for sub, feed_url, require_hiring_tag in feeds:
        if not is_time_budget_ok(40.0):
            break
        try:
            resp = requests.get(feed_url, headers=headers, timeout=16)
            if resp.status_code != 200:
                print(f"[FETCH] Reddit {sub} returned HTTP {resp.status_code}; skipping.")
                continue
            parsed = feedparser.parse(resp.content)
            for entry in parsed.entries[:20]:
                title = (entry.get("title") or "").strip()
                low_title = title.lower()
                if "[for hire]" in low_title or "[offer]" in low_title:
                    continue
                if require_hiring_tag and not ("[hiring]" in low_title or "[task]" in low_title):
                    continue
                if not require_hiring_tag and not any(k in low_title for k in ("[hiring]", "paid", "budget", "hire", "freelance")):
                    continue

                link = (entry.get("link") or "").strip()
                raw_id = entry.get("id") or link
                jid = f"rd_{hashlib.md5(raw_id.encode()).hexdigest()[:12]}"
                if jid in jobs_by_id:
                    continue

                summary = clean_html(entry.get("summary") or "")
                combined = f"{title} {summary}"
                money = re.search(
                    r"(\$\s?\d[\d,]*(?:\s?[-–]\s?\$?\d[\d,]*)?(?:\s?/hr|\s?/hour)?)",
                    combined,
                    re.IGNORECASE,
                )
                budget_display = money.group(1) if money else "غير محددة (Reddit)"
                is_hourly = "/hr" in budget_display.lower() or "/hour" in budget_display.lower()

                budget_usd = None
                if money:
                    digits = re.findall(r"\d[\d,]*", money.group(1))
                    if digits:
                        try:
                            budget_usd = float(digits[-1].replace(",", ""))
                        except ValueError:
                            budget_usd = None

                age_minutes = None
                published_parsed = entry.get("published_parsed") or entry.get("updated_parsed")
                if published_parsed:
                    pub_ts = datetime(*published_parsed[:6], tzinfo=timezone.utc).timestamp()
                    age_minutes = round((time.time() - pub_ts) / 60.0, 1)

                jobs_by_id[jid] = {
                    "id": jid,
                    "source": f"Reddit ({sub})",
                    "title": title,
                    "url": link,
                    "description": (summary or title)[:2400],
                    "budget_display": budget_display,
                    "budget_usd": budget_usd,
                    "is_hourly": is_hourly,
                    "bid_count": None,
                    "age_minutes": age_minutes,
                    "payment_verified": None,
                    "lang": "en",
                }
        except Exception as exc:
            print(f"[FETCH] Reddit {sub} warning: {exc}")

    jobs = list(jobs_by_id.values())
    print(f"[FETCH] Reddit collected {len(jobs)} candidate hiring posts.")
    return jobs


# ==============================================================================
# 6. Zero-Cost Local Pre-Filter
# ==============================================================================
def prefilter_jobs(all_jobs: list, seen_set: set) -> tuple:
    """Filter jobs locally at $0 API cost before touching Gemini."""
    candidates = []
    rejected_ids = []

    for job in all_jobs:
        jid = job["id"]
        if not TEST_MODE and jid in seen_set:
            continue

        blob = f"{job['title']} {job['description']}".lower()

        if any(junk in blob for junk in JUNK_KEYWORDS):
            rejected_ids.append(jid)
            continue

        has_niche = any(kw in blob for kw in NICHE_KEYWORDS)
        has_strong_niche = any(kw in blob for kw in STRONG_NICHE_KEYWORDS)
        if not has_niche:
            rejected_ids.append(jid)
            continue

        if not TEST_MODE:
            if job["age_minutes"] is not None and job["age_minutes"] > MAX_JOB_AGE_MINUTES:
                rejected_ids.append(jid)
                continue
            if job["bid_count"] is not None and job["bid_count"] > MAX_BIDS:
                rejected_ids.append(jid)
                continue
            if job["source"] == "Freelancer.com" and job["payment_verified"] is False:
                rejected_ids.append(jid)
                continue

            if job["budget_usd"] is not None:
                min_needed = MIN_HOURLY_USD if job["is_hourly"] else MIN_BUDGET_USD
                if job["budget_usd"] < min_needed:
                    rejected_ids.append(jid)
                    continue
            else:
                # Allow unknown budget on Reddit/Mostaql only if strong niche keyword matched
                if job["source"] == "Freelancer.com" or not has_strong_niche:
                    rejected_ids.append(jid)
                    continue

        candidates.append(job)

    if TEST_MODE:
        selected = candidates[:3]
        if len(selected) < 3:
            picked_ids = {j["id"] for j in selected}
            for job in all_jobs:
                if job["id"] not in picked_ids:
                    selected.append(job)
                    picked_ids.add(job["id"])
                if len(selected) >= 3:
                    break
        return selected, []

    return candidates[:MAX_BATCH_SIZE], rejected_ids


# ==============================================================================
# 7. Two-Stage AI Funnel (Batch Scoring -> Proposal & Action Plan)
# ==============================================================================
def batch_score_jobs(client: genai.Client, models_map: dict, jobs: list) -> dict:
    """Stage 1: Evaluate up to 10 jobs in ONE structured JSON request (LIGHT_PRIORITY)."""
    compact = [
        {
            "id": j["id"],
            "source": j["source"],
            "title": j["title"],
            "budget": j["budget_display"],
            "description": j["description"][:1200],
        }
        for j in jobs
    ]

    prompt = f"""You are a sharp freelance opportunity screener evaluating projects for:
{FREELANCER_PROFILE}

Score each job from 1 to 10:
- 9-10: Ideal niche match (Excel VBA, Power BI, Python Automation, Web Scraping, Data Cleaning), clear scope, realistic budget, fast AI-assisted delivery.
- 7-8: Strong practical fit worth applying immediately.
- 1-6: Poor fit, vague spam, unrealistic mega-project for tiny budget, or outside core niches.

Return ONLY a valid JSON array (no markdown outside JSON):
[
  {{
    "id": "exact input id",
    "score": 8,
    "language": "ar or en matching the job post",
    "reason": "1 concise Arabic sentence justifying the score"
  }}
]

Jobs:
{json.dumps(compact, ensure_ascii=False)}
"""
    result, used_model = call_gemini_json(client, models_map, "light", prompt)
    scores = {}
    if isinstance(result, list):
        for item in result:
            if not isinstance(item, dict) or not item.get("id"):
                continue
            try:
                val = int(item.get("score", 0))
            except (TypeError, ValueError):
                val = 0
            scores[str(item["id"])] = {
                "score": max(1, min(10, val)),
                "language": str(item.get("language", "en")).lower(),
                "reason": str(item.get("reason", "تقييم تلقائي")).strip(),
                "model": used_model or "unknown",
            }
    return scores


def generate_proposal_and_plan(client: genai.Client, models_map: dict, job: dict, score_info: dict):
    """Stage 2: Write human solution-first proposal + quick action plan (HEAVY_PRIORITY)."""
    lang = score_info.get("language") or job.get("lang") or "en"
    lang_rule = (
        "Write `proposal` in crisp, natural, practical Arabic (NO clichés like 'تحية طيبة وبعد' or 'أتمنى أن تكون بخير')."
        if lang.startswith("ar")
        else "Write `proposal` in crisp, natural business English (ZERO robotic openers like 'I hope this finds you well' or 'Dear Sir/Madam')."
    )

    prompt = f"""You are writing a high-converting freelance proposal and a quick technical action plan for:
{FREELANCER_PROFILE}

Project:
- Source: {job['source']}
- Title: {job['title']}
- Budget: {job['budget_display']}
- Description:
{job['description']}

Requirements for `proposal`:
- {lang_rule}
- Short, human, direct (4 to 6 sentences, under 125 words).
- Start sentence 1 directly inside the client's exact technical bottleneck.
- Briefly outline the exact implementation approach (Excel VBA logic, Power BI DAX/Power Query, Python script, or scraping pipeline) and fast turnaround.
- End with 1 smart clarifying question that invites a quick reply.

Requirements for `action_plan`:
- Always write `action_plan` in clear Arabic with English technical terms.
- 4 to 6 concrete, immediately usable technical steps (libraries, data schema, edge cases, and a quick-win sample/deliverable).

Return ONLY valid JSON:
{{
  "proposal": "...",
  "action_plan": "..."
}}
"""
    result, used_model = call_gemini_json(client, models_map, "heavy", prompt)
    if isinstance(result, dict) and result.get("proposal"):
        return {
            "proposal": str(result.get("proposal", "")).strip(),
            "action_plan": str(result.get("action_plan", "")).strip(),
            "model": used_model or "unknown",
        }
    return None


# ==============================================================================
# 8. Discord Webhook Sender with Smart Chunking (Respecting All Discord Limits)
# ==============================================================================
def split_text_chunks(text: str, max_len: int = 1850) -> list:
    if len(text) <= max_len:
        return [text]
    chunks = []
    rest = text
    while len(rest) > max_len:
        cut = rest.rfind("\n", 0, max_len)
        if cut < max_len // 2:
            cut = rest.rfind(" ", 0, max_len)
        if cut < max_len // 2:
            cut = max_len
        chunks.append(rest[:cut].rstrip())
        rest = rest[cut:].lstrip()
    if rest:
        chunks.append(rest)
    return chunks


def post_to_discord(webhook_url: str, payload: dict) -> bool:
    if not webhook_url:
        print("[DISCORD] No webhook URL configured.")
        return False
    for attempt in range(2):
        try:
            resp = requests.post(webhook_url, json=payload, timeout=15)
            if resp.status_code in (200, 204):
                time.sleep(1.1)
                return True
            if resp.status_code == 429:
                wait_s = 2.5
                try:
                    wait_s = float(resp.json().get("retry_after", 2.0)) + 0.5
                except Exception:
                    pass
                print(f"[DISCORD] Rate limited (429); sleeping {wait_s:.1f}s...")
                time.sleep(wait_s)
                continue
            print(f"[DISCORD] Delivery failed HTTP {resp.status_code}: {resp.text[:250]}")
            return False
        except Exception as exc:
            print(f"[DISCORD] Network error (attempt {attempt + 1}): {exc}")
            time.sleep(1.5)
    return False


def send_discord_alert(job: dict, score_info: dict, generated: dict) -> bool:
    score = score_info["score"]
    is_gold = (score >= GOLD_SCORE_THRESHOLD) and (not TEST_MODE)

    if is_gold:
        target_webhook = DISCORD_WEBHOOK_GOLD or DISCORD_WEBHOOK_NORMAL
        color = 0xF59E0B
        tier_badge = "🔥 فرصة ذهبية"
    else:
        target_webhook = DISCORD_WEBHOOK_NORMAL or DISCORD_WEBHOOK_GOLD
        color = 0x10B981
        tier_badge = "🧪 [TEST] معاينة" if TEST_MODE else "✅ فرصة جيدة"

    title = f"{tier_badge} ({score}/10) — {job['title']}"[:250]

    meta_parts = []
    if job.get("bid_count") is not None:
        meta_parts.append(f"العروض: {job['bid_count']}")
    if job.get("age_minutes") is not None:
        meta_parts.append(f"منذ: {int(job['age_minutes'])} د")
    meta_value = " | ".join(meta_parts) if meta_parts else "مباشر"

    fields = [
        {"name": "المصدر", "value": str(job["source"])[:1024], "inline": True},
        {"name": "الميزانية", "value": str(job["budget_display"])[:1024], "inline": True},
        {"name": "التقييم", "value": f"**{score}/10**"[:1024], "inline": True},
        {"name": "المنافسة والتوقيت", "value": meta_value[:1024], "inline": True},
        {"name": "سبب التقييم", "value": (score_info.get("reason") or "مطابق لمهاراتك")[:1024], "inline": False},
    ]

    proposal_clean = generated["proposal"].replace("```", "'''")
    plan_clean = generated["action_plan"]

    proposal_section = f"📋 **العرض الجاهز للنسخ (اضغط للنسخ):**\n```text\n{proposal_clean}\n```"
    plan_section = f"🛠️ **مسودة الحل وخطة العمل السريعة:**\n{plan_clean}"
    combined_desc = f"{proposal_section}\n\n{plan_section}"

    # Guarantee embed stays strictly under 4096 description chars and 6000 total embed chars
    fields_char_len = sum(len(f["name"]) + len(f["value"]) for f in fields) + len(title) + 120
    safe_desc_budget = min(3800, max(1200, 5600 - fields_char_len))

    overflow_messages = []
    if len(combined_desc) <= safe_desc_budget:
        embed_desc = combined_desc
    elif len(proposal_section) <= safe_desc_budget:
        embed_desc = proposal_section
        overflow_messages = split_text_chunks(plan_section, 1850)
    else:
        embed_desc = "📋 **العرض وخطة العمل مقسّمان أدناه تلقائياً لتجاوز حد Discord:**"
        for part in split_text_chunks(proposal_clean, 1750):
            overflow_messages.append(f"```text\n{part}\n```")
        overflow_messages.extend(split_text_chunks(plan_section, 1850))

    embed = {
        "title": title,
        "url": job["url"],
        "description": embed_desc[:4096],
        "color": color,
        "fields": fields,
        "footer": {
            "text": f"Light: {score_info.get('model')} | Heavy: {generated.get('model')}"
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    ok = post_to_discord(target_webhook, {"embeds": [embed]})
    if ok:
        for idx, msg in enumerate(overflow_messages, start=1):
            content = f"📎 **تكملة ({idx}/{len(overflow_messages)}):**\n{msg}"[:2000]
            post_to_discord(target_webhook, {"content": content})
        channel_name = "GOLD" if is_gold else "NORMAL"
        print(f"[DISCORD] Delivered {job['id']} (score={score}) -> {channel_name}.")
    return ok


# ==============================================================================
# 9. Main Orchestrator
# ==============================================================================
def main():
    zero_call_active = not TEST_MODE
    print("=" * 68)
    print("[BOOT] AI Freelance Sniper Agent")
    print(
        f"[MODE] GITHUB_EVENT_NAME={GITHUB_EVENT_NAME or 'local'} | "
        f"TEST_MODE={TEST_MODE} ({'workflow_dispatch' if GITHUB_EVENT_NAME == 'workflow_dispatch' else GITHUB_EVENT_NAME or 'local'}) | "
        f"Zero-Call Guard={'ACTIVE' if zero_call_active else 'BYPASSED (TEST)'}"
    )
    print("=" * 68)

    if not GEMINI_API_KEY:
        print("[ERROR] Missing GEMINI_API_KEY environment secret.")
        sys.exit(1)
    if not (DISCORD_WEBHOOK_GOLD or DISCORD_WEBHOOK_NORMAL):
        print("[ERROR] Missing Discord webhook secrets (DISCORD_WEBHOOK_GOLD / DISCORD_WEBHOOK_NORMAL).")
        sys.exit(1)

    seen_list = load_seen_ids()
    seen_set = set(seen_list)
    print(f"[STATE] Loaded {len(seen_set)} seen job IDs.")

    all_jobs = []
    all_jobs.extend(fetch_freelancer_jobs())
    all_jobs.extend(fetch_mostaql_jobs())
    all_jobs.extend(fetch_reddit_jobs())
    print(f"[FETCH] Total raw jobs collected across all platforms: {len(all_jobs)}")

    candidates, rejected_ids = prefilter_jobs(all_jobs, seen_set)
    print(f"[FILTER] Candidates after local pre-filter: {len(candidates)} | Locally rejected: {len(rejected_ids)}")

    # Zero-Call Guard: exit cleanly with ZERO Gemini API calls if no candidate jobs exist
    if not candidates:
        print("[ZERO-CALL GUARD] 0 candidate jobs found -> Exiting cleanly with 0 Gemini API calls.")
        if not TEST_MODE and rejected_ids:
            seen_list.extend(rejected_ids)
            save_seen_ids(seen_list)
        return

    # Lazy Gemini Client & Model Discovery (only reached when >= 1 candidate job exists)
    client = genai.Client(api_key=GEMINI_API_KEY)
    models_map = discover_models(client)
    if not models_map["light"] and not models_map["heavy"]:
        print("[ERROR] No eligible Gemini models discovered.")
        sys.exit(1)

    scores = batch_score_jobs(client, models_map, candidates)
    print(f"[SCORING] Batch-scored {len(scores)}/{len(candidates)} candidate jobs in 1 call.")

    alerts_sent = 0
    processed_ids = list(rejected_ids)

    for job in candidates:
        processed_ids.append(job["id"])
        if not is_time_budget_ok(30.0):
            break

        info = scores.get(job["id"])
        if not info:
            if TEST_MODE:
                info = {"score": 5, "language": job.get("lang", "en"), "reason": "معاينة تجريبية", "model": "fallback"}
            else:
                continue

        score = info["score"]
        print(f"[EVAL] {job['id']} | {job['source']} | Score={score}/10 | {job['title'][:65]}")

        qualifies = (score >= MIN_SCORE_TO_NOTIFY) or (TEST_MODE and score >= 1)
        if not qualifies:
            continue

        if alerts_sent >= MAX_ALERTS_PER_RUN:
            print(f"[GUARD] Reached MAX_ALERTS_PER_RUN ({MAX_ALERTS_PER_RUN}).")
            break

        generated = generate_proposal_and_plan(client, models_map, job, info)
        if not generated:
            print(f"[WRITER] Skipping {job['id']} due to generation failure.")
            continue

        if send_discord_alert(job, info, generated):
            alerts_sent += 1

    if TEST_MODE:
        print("[TEST_MODE] Run complete. seen_jobs.json intentionally NOT modified.")
    else:
        seen_list.extend(processed_ids)
        save_seen_ids(seen_list)

    elapsed = time.monotonic() - START_TIME
    print(f"[DONE] Sent {alerts_sent} Discord alert(s) in {elapsed:.1f}s | DEAD_MODELS={sorted(DEAD_MODELS)}")


if __name__ == "__main__":
    main()
