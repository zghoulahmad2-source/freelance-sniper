import sys

if hasattr(sys.stdout, "reconfigure"):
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
# 1. Runtime Configuration & Strict Manual-Only TEST_MODE Guard
# ==============================================================================
START_MONO = time.monotonic()
MAX_RUNTIME_SECONDS = 480
MAX_BATCH_SIZE = 10
MAX_ALERTS_PER_RUN = 5
MAX_SEEN_CAP = 1500
MIN_SCORE_TO_SEND = 7
GOLD_SCORE_THRESHOLD = 9
SEEN_FILE = "seen_jobs.json"

GITHUB_EVENT_NAME = os.getenv("GITHUB_EVENT_NAME", "").strip().lower()
INPUT_TEST_MODE = os.getenv("INPUT_TEST_MODE", "false").strip().lower()
TEST_MODE = (GITHUB_EVENT_NAME == "workflow_dispatch" and INPUT_TEST_MODE == "true")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
DISCORD_WEBHOOK_GOLD = os.getenv("DISCORD_WEBHOOK_GOLD", "").strip()
DISCORD_WEBHOOK_NORMAL = os.getenv("DISCORD_WEBHOOK_NORMAL", "").strip() or DISCORD_WEBHOOK_GOLD

TIER_BADGES = {
    1: "🥇 المستوى 1 — سوق عربي/خليجي",
    2: "🥈 المستوى 2 — عملاء مباشرين",
    3: "🥉 المستوى 3 — عقود تقنية عن بُعد",
}

# ==============================================================================
# 2. Gemini Dynamic Discovery, Priority Chains & DEAD_MODELS Memory
# ==============================================================================
EXCLUDED_MODEL_SUBSTRINGS = (
    "gemini-2.",
    "gemini-1.",
    "embedding",
    "imagen",
    "veo",
    "aqa",
    "tts",
    "audio",
    "robotics",
    "computer-use",
    "learnlm",
    "vision",
    "bisociative",
)

LIGHT_PRIORITY = [
    "gemini-4-hydrogen",
    "hydrogen",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
    "flash",
    "lite",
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
    "flash",
]

DEAD_MODELS = set()

# ==============================================================================
# 3. Local Zero-Cost Filter Keywords (100% AI-Solvable Niches)
# ==============================================================================
STRONG_NICHE_KEYWORDS = [
    "python", "automation", "automate", "scraping", "scraper", "web scrape",
    "crawler", "excel", "vba", "macro", "macros", "power bi", "powerbi",
    "dax", "power query", "sql", "data cleaning", "data clean", "dashboard",
    "pandas", "api", "webhook", "json", "csv", "bot", "script", "scripting",
    "etl", "google sheets", "apps script", "selenium", "playwright",
    "beautifulsoup", "regex", "xml", "report automation",
    "أتمتة", "اتمتة", "أتمته", "بايثون", "إكسل", "اكسل", "ماكرو",
    "باور بي آي", "باور بي", "تحليل بيانات", "استخراج بيانات", "سحب بيانات",
    "تنظيف بيانات", "كشط", "سكربت", "داشبورد", "لوحة تحكم", "برمجة",
    "بوت", "جداول", "تقارير", "معادلات", "بيانات", "مخزون", "جرد",
]

REMOTE_CONTRACT_KEYWORDS = [
    "python", "automation", "data", "excel", "power bi", "scraping",
    "scraper", "sql", "analytics", "etl", "pandas", "script", "contract",
    "freelance", "api", "dashboard", "vba",
]

EXCLUDE_KEYWORDS = [
    "on-site", "onsite", "relocation", "in-person", "video editing",
    "video editor", "premiere pro", "after effects", "voiceover", "voice over",
    "graphic logo", "logo design", "photoshop", "illustrator",
    "physical delivery", "cold calling", "telemarketing", "door to door",
    "interior design", "3d character", "unity game", "unreal engine",
    "tiktok dance", "ugc creator", "field engineer", "driving license",
    "تصميم شعار", "مونتاج فيديو", "تعليق صوتي", "فوتوشوب", "حضور ميداني",
    "عمل مكتبي حضوري", "توصيل طلبات", "مبيعات ميدانية", "تصميم معماري",
    "ديكور داخلي", "مكالمات مبيعات",
]


def time_remaining() -> float:
    return MAX_RUNTIME_SECONDS - (time.monotonic() - START_MONO)


def has_time_budget(min_seconds: float = 25.0) -> bool:
    rem = time_remaining()
    if rem < min_seconds:
        print(f"[GUARD] Runtime budget low ({rem:.1f}s left). Stopping gracefully.")
        return False
    return True


def clean_html_text(raw: str) -> str:
    if not raw:
        return ""
    soup = BeautifulSoup(raw, "html.parser")
    text = soup.get_text(" ", strip=True)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def short_hash(value: str) -> str:
    return hashlib.md5(value.encode("utf-8", errors="ignore")).hexdigest()[:12]


# ==============================================================================
# 4. Persistence (seen_jobs.json with Rolling Cap of 1,500 IDs)
# ==============================================================================
def load_seen_ids() -> list:
    if not os.path.exists(SEEN_FILE):
        return []
    try:
        with open(SEEN_FILE, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            raw_list = data.get("seen")
            if not isinstance(raw_list, list):
                raw_list = data.get("seen_ids", [])
            return [str(x) for x in raw_list if x]
        if isinstance(data, list):
            return [str(x) for x in data if x]
        return []
    except Exception as exc:
        print(f"[STATE] Could not read {SEEN_FILE}: {exc}")
        return []


def save_seen_ids(seen_list: list) -> None:
    deduped = list(dict.fromkeys(str(x) for x in seen_list if x))
    trimmed = deduped[-MAX_SEEN_CAP:]
    payload = {
        "seen": trimmed,
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    with open(SEEN_FILE, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    print(f"[STATE] Persisted {len(trimmed)} IDs to {SEEN_FILE} (cap={MAX_SEEN_CAP}).")


# ==============================================================================
# 5. Dynamic Model Discovery & Tiered Gemini Caller
# ==============================================================================
def discover_models(client: genai.Client) -> tuple:
    print("[GEMINI] Dynamically discovering eligible models via client.models.list()...")
    eligible = []
    try:
        for model in client.models.list():
            name = (getattr(model, "name", "") or "").replace("models/", "").strip()
            if not name:
                continue
            low = name.lower()
            if "gemini" not in low:
                continue
            if any(bad in low for bad in EXCLUDED_MODEL_SUBSTRINGS):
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
        print(f"[GEMINI] client.models.list() warning: {exc}")

    def rank(priority_tokens: list) -> list:
        ordered = []
        used = set()
        for token in priority_tokens:
            matches = [m for m in eligible if token in m.lower() and m not in used]
            matches.sort(key=lambda x: (len(x), x))
            for m in matches:
                ordered.append(m)
                used.add(m)
        for m in sorted(eligible):
            if m not in used:
                ordered.append(m)
                used.add(m)
        return ordered

    light_models = rank(LIGHT_PRIORITY)
    heavy_models = rank(HEAVY_PRIORITY)
    print(f"[GEMINI] Eligible models found: {len(eligible)}")
    print(f"[GEMINI] LIGHT top-5: {light_models[:5]}")
    print(f"[GEMINI] HEAVY top-5: {heavy_models[:5]}")
    return light_models, heavy_models


def extract_json_robust(raw_text: str):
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
    for open_ch, close_ch in (("[", "]"), ("{", "}")):
        start = text.find(open_ch)
        end = text.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    return None


def call_gemini_json(client: genai.Client, models: list, tier_label: str, prompt: str):
    if not models:
        print(f"[GEMINI] No models available for {tier_label}.")
        return None, None

    for model_name in models:
        if model_name in DEAD_MODELS:
            continue
        if not has_time_budget(20.0):
            return None, None

        for attempt in range(3):
            try:
                response = client.models.generate_content(model=model_name, contents=prompt)
                raw = getattr(response, "text", "") or ""
                parsed = extract_json_robust(raw)
                if parsed is not None:
                    print(f"[GEMINI] OK ({tier_label}) -> {model_name}")
                    return parsed, model_name
                print(f"[GEMINI] Malformed JSON from {model_name}; switching model.")
                break
            except Exception as exc:
                err = str(exc).lower()
                if "404" in err or "not found" in err:
                    print(f"[GEMINI] 404 on {model_name} -> DEAD_MODELS.")
                    DEAD_MODELS.add(model_name)
                    break
                if "429" in err or "resource_exhausted" in err or "quota" in err:
                    print(f"[GEMINI] 429/Quota on {model_name} -> DEAD_MODELS immediately.")
                    DEAD_MODELS.add(model_name)
                    break
                if "503" in err or "unavailable" in err or "overloaded" in err:
                    if attempt < 2:
                        wait_s = 3 if attempt == 0 else 6
                        print(f"[GEMINI] 503 on {model_name} (retry {attempt + 1}/2 in {wait_s}s)...")
                        time.sleep(wait_s)
                        continue
                    print(f"[GEMINI] 503 persisted on {model_name}; falling back.")
                    break
                print(f"[GEMINI] Error on {model_name}: {exc}")
                break

    print(f"[GEMINI] All models exhausted for {tier_label}.")
    return None, None


# ==============================================================================
# 6. ALL 7 FREE JOB SOURCES (3 Priority Tiers — Isolated try/except + Timeouts)
# ==============================================================================
def fetch_mostaql_jobs() -> list:
    """Tier 1: Scrape Mostaql across development, data-science, business, engineering."""
    print("[TIER 1] Fetching Mostaql (مستقل) across 4 categories...")
    urls = [
        "https://mostaql.com/projects?category=development",
        "https://mostaql.com/projects?category=data-science",
        "https://mostaql.com/projects?category=business",
        "https://mostaql.com/projects?category=engineering-architecture",
    ]
    found = {}

    for url in urls:
        if not has_time_budget(45.0):
            break
        try:
            resp = cffi_requests.get(
                url,
                impersonate="chrome",
                headers={"Accept-Language": "ar,en;q=0.8"},
                timeout=16,
            )
            body_low = resp.text.lower()
            if resp.status_code != 200 or "just a moment" in body_low or "cf-browser-verification" in body_low:
                print(f"[TIER 1] Mostaql Cloudflare/HTTP {resp.status_code} on {url}; skipping gracefully.")
                continue

            soup = BeautifulSoup(resp.text, "html.parser")
            rows = soup.select("tr.project-row") or soup.select(".project-row, article")

            for row in rows[:15]:
                anchor = row.select_one("h2 a[href*='/project/'], a[href*='/project/']")
                if not anchor:
                    continue
                href = (anchor.get("href") or "").strip()
                if href.startswith("/"):
                    href = "https://mostaql.com" + href
                title = anchor.get_text(" ", strip=True)
                if not title or not href:
                    continue

                id_match = re.search(r"/project/(\d+)", href)
                jid = f"mq_{id_match.group(1)}" if id_match else f"mq_{short_hash(href)}"
                if jid in found:
                    continue

                brief = row.select_one("p.project__brief, .project__brief, p")
                desc = brief.get_text(" ", strip=True) if brief else title

                budget_el = row.select_one("[data-type='budget'], .budget, span[dir='ltr']")
                budget = budget_el.get_text(" ", strip=True) if budget_el else "غير محددة (مستقل)"

                found[jid] = {
                    "id": jid,
                    "platform": "مستقل (Mostaql)",
                    "priority_tier": 1,
                    "title": title,
                    "url": href,
                    "description": desc[:2200],
                    "budget": budget,
                    "lang": "ar",
                }
        except Exception as exc:
            print(f"[TIER 1] Mostaql error on {url}: {exc}")

    jobs = list(found.values())
    print(f"[TIER 1] Mostaql collected {len(jobs)} unique projects.")
    return jobs


def fetch_khamsat_requests() -> list:
    """Tier 1: Scrape latest buyer requests from Khamsat community requests."""
    print("[TIER 1] Fetching Khamsat Requests (طلبات خمسات)...")
    url = "https://khamsat.com/community/requests"
    found = {}
    try:
        resp = cffi_requests.get(
            url,
            impersonate="chrome",
            headers={"Accept-Language": "ar,en;q=0.8"},
            timeout=16,
        )
        body_low = resp.text.lower()
        if resp.status_code != 200 or "just a moment" in body_low or "cf-browser-verification" in body_low:
            print(f"[TIER 1] Khamsat blocked/HTTP {resp.status_code}; skipping gracefully.")
            return []

        soup = BeautifulSoup(resp.text, "html.parser")
        rows = soup.select("tr.forum_post, .forum_post, tbody tr, article")

        for row in rows[:25]:
            anchor = row.select_one("h3 a[href*='/community/requests/'], a[href*='/community/requests/']")
            if not anchor:
                continue
            href = (anchor.get("href") or "").strip()
            if href.startswith("/"):
                href = "https://khamsat.com" + href
            title = anchor.get_text(" ", strip=True)
            if not title or not href:
                continue

            id_match = re.search(r"/requests/(\d+)", href)
            jid = f"kh_{id_match.group(1)}" if id_match else f"kh_{short_hash(href)}"
            if jid in found:
                continue

            snippet_el = row.select_one("p, .details, .post_content")
            snippet = snippet_el.get_text(" ", strip=True) if snippet_el else title

            found[jid] = {
                "id": jid,
                "platform": "خمسات (Khamsat Requests)",
                "priority_tier": 1,
                "title": title,
                "url": href,
                "description": snippet[:2200],
                "budget": "طلب مشتري (خمسات)",
                "lang": "ar",
            }
    except Exception as exc:
        print(f"[TIER 1] Khamsat error: {exc}")

    jobs = list(found.values())
    print(f"[TIER 1] Khamsat collected {len(jobs)} buyer requests.")
    return jobs


def fetch_nafezly_jobs() -> list:
    """Tier 1: Scrape latest open projects from Nafezly."""
    print("[TIER 1] Fetching Nafezly (نفّذلي) open projects...")
    url = "https://nafezly.com/projects"
    found = {}
    try:
        resp = cffi_requests.get(
            url,
            impersonate="chrome",
            headers={"Accept-Language": "ar,en;q=0.8"},
            timeout=16,
        )
        body_low = resp.text.lower()
        if resp.status_code != 200 or "just a moment" in body_low or "cf-browser-verification" in body_low:
            print(f"[TIER 1] Nafezly blocked/HTTP {resp.status_code}; skipping gracefully.")
            return []

        soup = BeautifulSoup(resp.text, "html.parser")
        cards = soup.select(".project-box, .project-card, article, div[class*='project']")
        if not cards:
            cards = soup.select("a[href*='/project/']")

        for card in cards[:30]:
            anchor = card if card.name == "a" else card.select_one("a[href*='/project/']")
            if not anchor:
                continue
            href = (anchor.get("href") or "").strip()
            if not href or "/projects" in href and "/project/" not in href:
                continue
            if href.startswith("/"):
                href = "https://nafezly.com" + href
            title = anchor.get_text(" ", strip=True)
            if not title or len(title) < 6:
                continue

            id_match = re.search(r"/project/(\d+)", href)
            jid = f"nz_{id_match.group(1)}" if id_match else f"nz_{short_hash(href)}"
            if jid in found:
                continue

            card_text = card.get_text(" ", strip=True)
            budget_match = re.search(r"(\$\s?\d[\d,]*(?:\s?-\s?\$?\d[\d,]*)?|\d[\d,]*\s?(?:دولار|ريال|\$))", card_text)
            budget = budget_match.group(1) if budget_match else "غير محددة (نفّذلي)"

            desc_el = card.select_one("p, .description, .project-description") if card.name != "a" else None
            desc = desc_el.get_text(" ", strip=True) if desc_el else card_text

            found[jid] = {
                "id": jid,
                "platform": "نفّذلي (Nafezly)",
                "priority_tier": 1,
                "title": title[:200],
                "url": href,
                "description": desc[:2200],
                "budget": budget,
                "lang": "ar",
            }
    except Exception as exc:
        print(f"[TIER 1] Nafezly error: {exc}")

    jobs = list(found.values())
    print(f"[TIER 1] Nafezly collected {len(jobs)} open projects.")
    return jobs


def fetch_reddit_jobs() -> list:
    """Tier 2: Poll 5 Reddit RSS feeds for direct client hiring/task posts."""
    print("[TIER 2] Fetching Reddit RSS (5 subreddits)...")
    feeds = [
        ("r/forhire", "https://www.reddit.com/r/forhire/new.rss?limit=20", True),
        ("r/hiring", "https://www.reddit.com/r/hiring/new.rss?limit=20", True),
        ("r/freelance_forhire", "https://www.reddit.com/r/freelance_forhire/new.rss?limit=20", True),
        ("r/slavelabour", "https://www.reddit.com/r/slavelabour/new.rss?limit=20", True),
        ("r/excel", "https://www.reddit.com/r/excel/new.rss?limit=15", False),
    ]
    headers = {"User-Agent": "python:ai-freelance-sniper-v3:1.0 (automated RSS monitor)"}
    found = {}

    for sub, feed_url, require_tag in feeds:
        if not has_time_budget(40.0):
            break
        try:
            resp = requests.get(feed_url, headers=headers, timeout=15)
            if resp.status_code != 200:
                print(f"[TIER 2] Reddit {sub} HTTP {resp.status_code}; skipping.")
                continue
            parsed = feedparser.parse(resp.content)
            for entry in parsed.entries[:20]:
                title = (entry.get("title") or "").strip()
                low_title = title.lower()
                if "[for hire]" in low_title or "[offer]" in low_title:
                    continue
                if require_tag and not any(t in low_title for t in ("[hiring]", "[task]", "hiring")):
                    continue

                link = (entry.get("link") or "").strip()
                raw_id = entry.get("id") or link or title
                jid = f"rd_{short_hash(raw_id)}"
                if jid in found:
                    continue

                summary = clean_html_text(entry.get("summary") or "")
                budget_match = re.search(
                    r"(\$\s?\d[\d,]*(?:\s?[-–]\s?\$?\d[\d,]*)?(?:\s?/hr|\s?/hour)?)",
                    f"{title} {summary}",
                    re.IGNORECASE,
                )
                budget = budget_match.group(1) if budget_match else "مذكورة بالمنشور"

                found[jid] = {
                    "id": jid,
                    "platform": f"Reddit ({sub})",
                    "priority_tier": 2,
                    "title": title,
                    "url": link,
                    "description": (summary or title)[:2200],
                    "budget": budget,
                    "lang": "en",
                }
        except Exception as exc:
            print(f"[TIER 2] Reddit {sub} warning: {exc}")

    jobs = list(found.values())
    print(f"[TIER 2] Reddit collected {len(jobs)} direct posts.")
    return jobs


def fetch_hn_jobs() -> list:
    """Tier 2: Poll Hacker News Freelance / Contract RSS."""
    print("[TIER 2] Fetching Hacker News Freelance RSS...")
    url = "https://hnrss.org/whoishiring/jobs?q=freelance+OR+contract+OR+python+OR+automation"
    headers = {"User-Agent": "python:ai-freelance-sniper-v3:1.0"}
    found = {}
    try:
        resp = requests.get(url, headers=headers, timeout=15)
        if resp.status_code != 200:
            print(f"[TIER 2] HN RSS HTTP {resp.status_code}; skipping.")
            return []
        parsed = feedparser.parse(resp.content)
        for entry in parsed.entries[:20]:
            title = (entry.get("title") or "").strip()
            link = (entry.get("link") or "").strip()
            raw_id = entry.get("id") or link or title
            jid = f"hn_{short_hash(raw_id)}"
            if jid in found:
                continue
            summary = clean_html_text(entry.get("summary") or "")
            found[jid] = {
                "id": jid,
                "platform": "Hacker News (Who's Hiring)",
                "priority_tier": 2,
                "title": title or summary[:110],
                "url": link,
                "description": (summary or title)[:2200],
                "budget": "عقد / حر (HN)",
                "lang": "en",
            }
    except Exception as exc:
        print(f"[TIER 2] HN RSS warning: {exc}")

    jobs = list(found.values())
    print(f"[TIER 2] Hacker News collected {len(jobs)} items.")
    return jobs


def fetch_remoteok_jobs() -> list:
    """Tier 3: Fetch RemoteOK JSON API and pre-filter locally for automation/data/contract."""
    print("[TIER 3] Fetching RemoteOK API...")
    url = "https://remoteok.com/api"
    headers = {"User-Agent": "python:ai-freelance-sniper-v3:1.0 (RemoteOK monitor)"}
    found = {}
    try:
        resp = requests.get(url, headers=headers, timeout=15)
        if resp.status_code != 200:
            print(f"[TIER 3] RemoteOK HTTP {resp.status_code}; skipping.")
            return []
        items = resp.json()
        if not isinstance(items, list) or len(items) <= 1:
            return []

        for item in items[1:45]:
            if not isinstance(item, dict):
                continue
            rid = item.get("id") or item.get("slug")
            if not rid:
                continue
            title = (item.get("position") or "").strip()
            company = (item.get("company") or "").strip()
            tags = " ".join(str(t) for t in (item.get("tags") or []))
            desc = clean_html_text(item.get("description") or "")
            blob = f"{title} {tags} {desc}".lower()

            if not any(k in blob for k in REMOTE_CONTRACT_KEYWORDS):
                continue

            jid = f"rok_{rid}"
            link = (item.get("url") or item.get("apply_url") or f"https://remoteok.com/remote-jobs/{rid}").strip()
            sal_min = item.get("salary_min")
            sal_max = item.get("salary_max")
            if sal_min and sal_max:
                budget = f"${sal_min:,}-${sal_max:,}"
            elif sal_min:
                budget = f"${sal_min:,}+"
            else:
                budget = "عن بُعد (RemoteOK)"

            found[jid] = {
                "id": jid,
                "platform": "RemoteOK",
                "priority_tier": 3,
                "title": f"{title} — {company}" if company else title,
                "url": link,
                "description": f"Tags: {tags}\n{desc}"[:2200],
                "budget": budget,
                "lang": "en",
            }
    except Exception as exc:
        print(f"[TIER 3] RemoteOK warning: {exc}")

    jobs = list(found.values())
    print(f"[TIER 3] RemoteOK collected {len(jobs)} matching listings.")
    return jobs


def fetch_wwr_jobs() -> list:
    """Tier 3: Fetch We Work Remotely Programming & Data RSS feeds."""
    print("[TIER 3] Fetching We Work Remotely RSS (Programming & Data)...")
    feeds = [
        ("WWR Programming", "https://weworkremotely.com/categories/remote-programming-jobs.rss"),
        ("WWR Data", "https://weworkremotely.com/categories/remote-data-jobs.rss"),
    ]
    headers = {"User-Agent": "python:ai-freelance-sniper-v3:1.0"}
    found = {}

    for label, feed_url in feeds:
        if not has_time_budget(40.0):
            break
        try:
            resp = requests.get(feed_url, headers=headers, timeout=15)
            if resp.status_code != 200:
                print(f"[TIER 3] {label} HTTP {resp.status_code}; skipping.")
                continue
            parsed = feedparser.parse(resp.content)
            for entry in parsed.entries[:20]:
                title = (entry.get("title") or "").strip()
                summary = clean_html_text(entry.get("summary") or "")
                blob = f"{title} {summary}".lower()
                if not any(k in blob for k in REMOTE_CONTRACT_KEYWORDS):
                    continue

                link = (entry.get("link") or "").strip()
                raw_id = entry.get("id") or link or title
                jid = f"wwr_{short_hash(raw_id)}"
                if jid in found:
                    continue

                found[jid] = {
                    "id": jid,
                    "platform": f"We Work Remotely ({label})",
                    "priority_tier": 3,
                    "title": title,
                    "url": link,
                    "description": (summary or title)[:2200],
                    "budget": "عن بُعد (WWR)",
                    "lang": "en",
                }
        except Exception as exc:
            print(f"[TIER 3] {label} warning: {exc}")

    jobs = list(found.values())
    print(f"[TIER 3] We Work Remotely collected {len(jobs)} matching listings.")
    return jobs


# ==============================================================================
# 7. Zero-Cost Local Pre-Filter & Priority Sorting
# ==============================================================================
def prefilter_jobs(jobs: list, seen_set: set) -> tuple:
    candidates = []
    rejected_ids = []

    for job in jobs:
        jid = job["id"]
        if not TEST_MODE and jid in seen_set:
            continue

        blob = f"{job['title']} {job['description']}".lower()

        if any(bad in blob for bad in EXCLUDE_KEYWORDS):
            rejected_ids.append(jid)
            continue

        hits = sum(1 for kw in STRONG_NICHE_KEYWORDS if kw in blob)
        if hits < 1:
            rejected_ids.append(jid)
            continue

        enriched = dict(job)
        enriched["keyword_hits"] = hits
        candidates.append(enriched)

    # Sort strictly by (priority_tier ascending, STRONG_NICHE_KEYWORDS hits descending)
    candidates.sort(key=lambda j: (j["priority_tier"], -j["keyword_hits"]))

    if TEST_MODE:
        selected = candidates[:3]
        if len(selected) < 3:
            picked = {j["id"] for j in selected}
            fallback_pool = sorted(jobs, key=lambda j: j["priority_tier"])
            for j in fallback_pool:
                if j["id"] not in picked:
                    copy_j = dict(j)
                    copy_j["keyword_hits"] = 0
                    selected.append(copy_j)
                    picked.add(j["id"])
                if len(selected) >= 3:
                    break
        return selected, []

    return candidates[:MAX_BATCH_SIZE], rejected_ids


# ==============================================================================
# 8. Two-Stage AI Funnel (100% AI-Solvable Scoring -> Proposal + Solver Prompt)
# ==============================================================================
def batch_score_jobs(client: genai.Client, light_models: list, candidates: list) -> dict:
    compact = [
        {
            "id": j["id"],
            "priority_tier": j["priority_tier"],
            "platform": j["platform"],
            "title": j["title"],
            "budget": j["budget"],
            "description": j["description"][:1100],
        }
        for j in candidates
    ]

    prompt = f"""You are evaluating freelance jobs for a "100% AI-Solvable Delivery" workflow where Gemini writes the COMPLETE deliverable in a single session and the user reviews and delivers it.

Strict Scoring Rubric (1 to 10):
- 9 to 10: Clear, self-contained digital deliverables Gemini can write completely right now (Python automation scripts, Web Scraping scripts, Excel VBA macros, Excel formulas/data cleaning, Power BI DAX/SQL queries, API/JSON pipelines). Give an extra priority boost to priority_tier 1 (Arabic/Gulf) and priority_tier 2 (direct clients).
- 7 to 8: Clear technical or data task quickly completable with Gemini + minor adjustments.
- 1 to 6 (AUTO-REJECT): Requires live human consulting/calls, on-site presence, paid third-party subscriptions, subjective creative branding, or massive multi-week enterprise systems.

Return ONLY a valid JSON array (no extra text):
[
  {{
    "id": "exact job id",
    "score": 9,
    "language": "ar or en matching the job post",
    "reason": "1 concise Arabic sentence explaining why Gemini can (or cannot) solve it 100% in one session"
  }}
]

Jobs:
{json.dumps(compact, ensure_ascii=False)}
"""
    parsed, used_model = call_gemini_json(client, light_models, "LIGHT", prompt)
    scores = {}
    if isinstance(parsed, list):
        for item in parsed:
            if not isinstance(item, dict) or not item.get("id"):
                continue
            try:
                sc = int(item.get("score", 0))
            except (TypeError, ValueError):
                sc = 0
            scores[str(item["id"])] = {
                "score": max(1, min(10, sc)),
                "language": str(item.get("language", "en")).lower(),
                "reason": str(item.get("reason", "تقييم تلقائي")).strip(),
                "model": used_model or "unknown",
            }
    return scores


def generate_proposal_and_plan(client: genai.Client, heavy_models: list, job: dict, score_info: dict):
    lang = score_info.get("language") or job.get("lang") or "en"
    lang_rule = (
        "Write `proposal` in crisp, natural, practical business Arabic (NO stiff openings like 'تحية طيبة وبعد' or 'أتمنى أن تكون بخير')."
        if lang.startswith("ar")
        else "Write `proposal` in sharp, direct business English (ZERO robotic clichés like 'I hope this finds you well' or 'Dear client')."
    )

    prompt = f"""You are preparing two ready-to-use assets for a "100% AI-Solvable Delivery" freelancer (Industrial Engineer specializing in Python Automation, Web Scraping, Excel VBA/Formulas, Power BI DAX/SQL, and Data Cleaning):

Job:
- Tier: {TIER_BADGES.get(job['priority_tier'], '')}
- Platform: {job['platform']}
- Title: {job['title']}
- Budget: {job['budget']}
- Description:
{job['description']}

Asset 1 (`proposal`):
- {lang_rule}
- Ultra-human, direct diagnostic message (4 to 6 short sentences, under 125 words).
- Jump straight into solving the client's exact technical requirement in sentence 1.
- Mention exact concrete technical approach (Python/VBA/DAX/SQL/Scraping) and fast turnaround.
- End with 1 short, smart clarifying question to invite a reply.

Asset 2 (`gemini_solver_prompt`):
- Write this ALWAYS in precise technical English.
- This is a COMPLETE, self-contained engineering prompt the user will copy-paste directly into a fresh Gemini chat the moment the client accepts.
- It must instruct Gemini to produce the 100% finished, runnable deliverable with ZERO placeholders (complete Python script, full VBA module, exact Excel formulas, DAX/SQL queries, setup/usage instructions, and error handling).
- Explicitly include instructions on how Gemini should ingest and adapt to any client sample file, CSV/Excel schema, URL, or credentials placeholder when the user attaches it.

Asset 3 (`estimated_delivery`):
- Very short delivery time estimate (e.g. "1-2 hours" or "2-4 hours").

Return ONLY valid JSON:
{{
  "proposal": "...",
  "gemini_solver_prompt": "...",
  "estimated_delivery": "1-2 hours"
}}
"""
    parsed, used_model = call_gemini_json(client, heavy_models, "HEAVY", prompt)
    if isinstance(parsed, dict) and parsed.get("proposal") and parsed.get("gemini_solver_prompt"):
        return {
            "proposal": str(parsed["proposal"]).strip(),
            "gemini_solver_prompt": str(parsed["gemini_solver_prompt"]).strip(),
            "estimated_delivery": str(parsed.get("estimated_delivery", "1-3 hours")).strip(),
            "model": used_model or "unknown",
        }
    return None


# ==============================================================================
# 9. Discord Embed Delivery with Automatic Safe Chunking
# ==============================================================================
def chunk_string(text: str, limit: int = 1850) -> list:
    if len(text) <= limit:
        return [text]
    chunks = []
    remaining = text
    while len(remaining) > limit:
        cut = remaining.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = remaining.rfind(" ", 0, limit)
        if cut < limit // 2:
            cut = limit
        chunks.append(remaining[:cut].rstrip())
        remaining = remaining[cut:].lstrip()
    if remaining:
        chunks.append(remaining)
    return chunks


def post_discord(webhook_url: str, payload: dict) -> bool:
    if not webhook_url:
        print("[DISCORD] Webhook URL missing.")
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
            print(f"[DISCORD] HTTP {resp.status_code}: {resp.text[:250]}")
            return False
        except Exception as exc:
            print(f"[DISCORD] Request error (attempt {attempt + 1}): {exc}")
            time.sleep(1.5)
    return False


def send_discord_alert(job: dict, score_info: dict, content_pack: dict) -> bool:
    score = score_info["score"]
    is_gold = score >= GOLD_SCORE_THRESHOLD
    webhook = DISCORD_WEBHOOK_GOLD if is_gold else DISCORD_WEBHOOK_NORMAL
    color = 0xF59E0B if is_gold else 0x10B981
    tier_badge = TIER_BADGES.get(job["priority_tier"], "🎯 فرصة")
    tier_icon = tier_badge.split()[0]

    prefix = "🧪 [TEST] " if TEST_MODE else ""
    title = f"{prefix}{tier_icon} ({score}/10) — {job['title']}"[:250]

    fields = [
        {"name": "مستوى الأولوية", "value": tier_badge[:1024], "inline": True},
        {"name": "المنصة", "value": str(job["platform"])[:1024], "inline": True},
        {"name": "الميزانية", "value": str(job["budget"])[:1024], "inline": True},
        {"name": "التقييم / التسليم", "value": f"**{score}/10** | ⏱️ {content_pack['estimated_delivery']}"[:1024], "inline": True},
        {"name": "سبب التقييم (100% AI-Solvable)", "value": (score_info.get("reason") or "قابل للحل الكامل عبر Gemini")[:1024], "inline": False},
    ]

    prop_clean = content_pack["proposal"].replace("```", "'''")
    solver_clean = content_pack["gemini_solver_prompt"].replace("```", "'''")

    prop_block = f"✍️ **العرض الجاهز للنسخ (Proposal):**\n```text\n{prop_clean}\n```"
    solver_block = f"🤖 **برومبت الحل الفوري (انسخه في Gemini لتوليد التسليم كاملاً):**\n```text\n{solver_clean}\n```"
    combined = f"{prop_block}\n\n{solver_block}"

    # Respect all Discord limits: field <= 1024, desc <= 4096, total embed <= 6000, follow-up <= 1950
    overhead = sum(len(f["name"]) + len(f["value"]) for f in fields) + len(title) + 180
    safe_desc_max = min(3800, max(1200, 5600 - overhead))

    followups = []
    if len(combined) <= safe_desc_max:
        embed_desc = combined
    elif len(prop_block) <= safe_desc_max:
        embed_desc = prop_block
        solver_chunks = chunk_string(solver_clean, 1750)
        for idx, ch in enumerate(solver_chunks, start=1):
            hdr = (
                f"🤖 **برومبت الحل الفوري (انسخه في Gemini لتوليد التسليم كاملاً) [{idx}/{len(solver_chunks)}]:**\n"
                if len(solver_chunks) > 1
                else "🤖 **برومبت الحل الفوري (انسخه في Gemini لتوليد التسليم كاملاً):**\n"
            )
            followups.append(f"{hdr}```text\n{ch}\n```"[:1950])
    else:
        embed_desc = "📌 **العرض وبرومبت الحل الفوري مُرسلان أدناه في مربعات كود مقسّمة تلقائياً:**"
        for ch in chunk_string(prop_clean, 1750):
            followups.append(f"✍️ **العرض الجاهز للنسخ (Proposal):**\n```text\n{ch}\n```"[:1950])
        for ch in chunk_string(solver_clean, 1750):
            followups.append(f"🤖 **برومبت الحل الفوري (انسخه في Gemini لتوليد التسليم كاملاً):**\n```text\n{ch}\n```"[:1950])

    embed = {
        "title": title,
        "url": job["url"],
        "description": embed_desc[:4096],
        "color": color,
        "fields": fields,
        "footer": {
            "text": f"Score: {score_info.get('model')} | Solver: {content_pack.get('model')}"
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    sent = post_discord(webhook, {"embeds": [embed]})
    if sent:
        for msg in followups:
            post_discord(webhook, {"content": msg[:1950]})
        channel_lbl = "GOLD" if is_gold else "NORMAL"
        print(f"[DISCORD] Sent {job['id']} (tier={job['priority_tier']}, score={score}) -> {channel_lbl}.")
    return sent


# ==============================================================================
# 10. Main Orchestrator
# ==============================================================================
def main():
    mode_desc = "TEST_MODE=True (Manual Dispatch Only)" if TEST_MODE else "LIVE MODE (TEST_MODE=False enforced)"
    print("=" * 72)
    print(f"[START] AI Freelance Sniper (100% AI-Solvable Edition) | {mode_desc}")
    print(f"[EVENT] GITHUB_EVENT_NAME={GITHUB_EVENT_NAME or 'local'} | INPUT_TEST_MODE={INPUT_TEST_MODE}")
    print("=" * 72)

    if not GEMINI_API_KEY:
        print("[ERROR] GEMINI_API_KEY secret is missing.")
        sys.exit(1)
    if not (DISCORD_WEBHOOK_GOLD or DISCORD_WEBHOOK_NORMAL):
        print("[ERROR] Discord webhook secrets are missing.")
        sys.exit(1)

    seen_list = load_seen_ids()
    seen_set = set(seen_list)
    print(f"[STATE] Loaded {len(seen_set)} seen IDs.")

    # Poll all 7 free sources (isolated per-source error handling)
    all_jobs = []
    all_jobs.extend(fetch_mostaql_jobs())
    all_jobs.extend(fetch_khamsat_requests())
    all_jobs.extend(fetch_nafezly_jobs())
    all_jobs.extend(fetch_reddit_jobs())
    all_jobs.extend(fetch_hn_jobs())
    all_jobs.extend(fetch_remoteok_jobs())
    all_jobs.extend(fetch_wwr_jobs())
    print(f"[FETCH] Total raw listings collected from 7 free sources: {len(all_jobs)}")

    candidates, rejected_ids = prefilter_jobs(all_jobs, seen_set)
    print(f"[FILTER] Candidates ready for Gemini: {len(candidates)} | Rejected locally: {len(rejected_ids)}")

    # Zero-Call Guard: exit cleanly with ZERO Gemini calls if no candidates
    if not candidates:
        print("[ZERO-CALL GUARD] 0 candidates -> Exiting cleanly with 0 Gemini API calls.")
        if not TEST_MODE and rejected_ids:
            seen_list.extend(rejected_ids)
            save_seen_ids(seen_list)
        return

    # Lazy Gemini Client & Dynamic Model Discovery
    client = genai.Client(api_key=GEMINI_API_KEY)
    light_models, heavy_models = discover_models(client)
    if not light_models and not heavy_models:
        print("[ERROR] No eligible Gemini models discovered.")
        sys.exit(1)

    scores = batch_score_jobs(client, light_models, candidates)
    print(f"[SCORING] Scored {len(scores)}/{len(candidates)} jobs in 1 batch call.")

    alerts_sent = 0
    processed_ids = list(rejected_ids)

    for job in candidates:
        processed_ids.append(job["id"])
        if not has_time_budget(30.0):
            break

        info = scores.get(job["id"])
        if not info:
            if TEST_MODE:
                info = {"score": 7, "language": job.get("lang", "en"), "reason": "معاينة تجريبية", "model": "test"}
            else:
                continue

        sc = info["score"]
        print(f"[EVAL] {job['id']} | Tier {job['priority_tier']} | {job['platform']} | Score={sc}/10 | {job['title'][:60]}")

        should_send = (sc >= MIN_SCORE_TO_SEND) or TEST_MODE
        if not should_send:
            continue
        if alerts_sent >= MAX_ALERTS_PER_RUN:
            print(f"[GUARD] Reached MAX_ALERTS_PER_RUN ({MAX_ALERTS_PER_RUN}).")
            break

        content_pack = generate_proposal_and_plan(client, heavy_models, job, info)
        if not content_pack:
            print(f"[WRITER] Failed generating proposal/solver prompt for {job['id']}.")
            continue

        if send_discord_alert(job, info, content_pack):
            alerts_sent += 1

    if TEST_MODE:
        print("[TEST_MODE] Completed safely without modifying seen_jobs.json.")
    else:
        seen_list.extend(processed_ids)
        save_seen_ids(seen_list)

    elapsed = time.monotonic() - START_MONO
    print(f"[DONE] Sent {alerts_sent} alert(s) in {elapsed:.1f}s | DEAD_MODELS={sorted(DEAD_MODELS)}")


if __name__ == "__main__":
    main()
