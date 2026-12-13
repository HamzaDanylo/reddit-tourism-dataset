import hashlib
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("DATA_DIR", REPO_ROOT / "data"))
MASTER_PARQUET = Path(os.getenv("MASTER_PARQUET", DATA_DIR / "master_dataset.parquet"))
RESULTS_DIR = REPO_ROOT / "results"
METRICS_FILE = RESULTS_DIR / "metrics.json"

EXPECTED_ROWS = 16_229_060
EXPECTED_POSTS = 680_303
EXPECTED_COMMENTS = 15_548_757

CHERNOBYL_PREMIERE = "2019-05-06"
GOT_FINAL_SEASON_PREMIERE = "2019-04-14"
GOT_FINALE = "2019-05-19"

BASELINE_MONTHS = ("2018-05", "2018-06", "2018-07", "2018-08", "2018-09", "2018-10")
PRE_PREMIERE_MONTHS = ("2019-03", "2019-04")
DUBROVNIK_PRE_MONTHS = ("2019-03",)
POST_PREMIERE_MONTHS = ("2019-05", "2019-06", "2019-07", "2019-08", "2019-09", "2019-10")

TOURISM_SUBREDDITS = ("travel", "solotravel", "roadtrip")
LOCAL_SUBREDDITS = {"chernobyl": ("ukraine",), "dubrovnik": ("croatia",)}
DUBROVNIK_ACTIVITY_SUBREDDIT = "dubrovnik"
FANDOM_SUBREDDITS = {
    "chernobyl": ("chernobyltv", "chernobyl", "tvchernobyl"),
    "got": ("gameofthrones",),
    "sopranos": ("thesopranos",),
}
CONTROL_SUBREDDITS = ("movies", "television")

CHERNOBYL_PATTERN = r"\b(chernobyl|chornobyl|chernobil|chornobil|tchernobyl|tschernobyl|pripyat|prypiat|pripjat)\b"
CHERNOBYL_PATTERN_ORIGINAL = r"\b(chernobyl|pripyat|prypiat|exclusion zone)\b"
DUBROVNIK_PATTERN = r"\bdubrovni(k|ka|ku|kom)\b"
DUBROVNIK_SHOW_PATTERN = r"\bking['’]?s landing\b"
DUBROVNIK_PATTERN_ORIGINAL = r"\b(dubrovnik|king's landing|kings landing|split croatia)\b"

CONTROL_DESTINATION_PATTERNS = {
    "chernobyl": {
        "krakow": r"\b(krakow|cracow)\b",
        "budapest": r"\bbudapest\b",
        "prague": r"\b(prague|praha)\b",
        "warsaw": r"\b(warsaw|warszawa)\b",
    },
    "dubrovnik": {
        "zadar": r"\bzadar\b",
        "hvar": r"\bhvar\b",
        "plitvice": r"\bplitvice\b",
        "kotor": r"\bkotor\b",
        "rovinj": r"\brovinj\b",
    },
}
UKRAINE_CONTROL_PATTERNS = {
    "lviv": r"\b(lviv|lvov|lwow)\b",
    "odesa": r"\b(odesa|odessa)\b",
}
CONTROL_GROUPS = {
    "chernobyl": {"cee": CONTROL_DESTINATION_PATTERNS["chernobyl"], "ukraine": UKRAINE_CONTROL_PATTERNS},
    "dubrovnik": {"adriatic": CONTROL_DESTINATION_PATTERNS["dubrovnik"]},
}
PRIMARY_CONTROL_GROUP = {"chernobyl": "cee", "dubrovnik": "adriatic"}
SPILLOVER_PATTERNS = {"chernobyl": {"kyiv": r"\b(kyiv|kiev)\b"}}
PRIMARY_H1 = {"basis": "authors", "population": "tourism", "pattern": "main", "contrast": "post_vs_baseline"}

EXCLUDED_AUTHORS = ("[deleted]", "automoderator")
BOT_NAME_PATTERN = "bot$"

PER_UNITS = 10_000
CONFIDENCE_LEVEL = 0.95

COHORT_START_MONTH = "2019-05"
H2_COHORTS = {
    "chernobyl_show": {"subreddits": ("chernobyltv", "tvchernobyl"), "entry_from": "2019-05-06", "control": "control_may"},
    "chernobyl_place": {"subreddits": ("chernobyl",), "entry_from": "2019-05-06", "control": "control_may"},
    "chernobyl_all": {"subreddits": ("chernobyltv", "chernobyl", "tvchernobyl"), "entry_from": "2019-05-06", "control": "control_may"},
    "got": {"subreddits": ("gameofthrones",), "entry_from": "2019-04-14", "control": "control_apr"},
    "sopranos": {"subreddits": ("thesopranos",), "entry_from": "2019-05-06", "control": "control_may"},
    "control_may": {"subreddits": ("movies", "television"), "entry_from": "2019-05-06", "control": None},
    "control_apr": {"subreddits": ("movies", "television"), "entry_from": "2019-04-14", "control": None},
}
H2_PRIMARY = {"cohort": "chernobyl_show", "version": "B_new_authors", "horizon": 60}
H2_PLACE_PATTERNS = {
    "chernobyl": r"\b(chernobyl|chornobyl|pripyat|prypiat|ukraine|kyiv|kiev)\b",
    "dubrovnik": r"\b(dubrovnik|croatia)\b",
}
H2_ACTIVITY_BINS = (0, 5)
H2_DIRECT_COMPARISONS = (("chernobyl_show", "sopranos"), ("chernobyl_all", "sopranos"))
H2_LEGACY_EXPECTED_PCT = {"Chernobyl": 2.2528, "Game of Thrones": 1.8303, "Control: r/movies (no Chernobyl)": 1.2496}
DATA_END_DATE = "2019-10-31"
PRIMARY_HORIZON_DAYS = 60
SENSITIVITY_HORIZONS_DAYS = (30, 60, 90)

H3_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-3-flash-preview",
    "gemini-3.5-flash",
)
H3_BATCH_SIZE = 20
H3_MAX_CHARS = 1200
H3_TITLE_CHARS = 300
H3_LABELS = ("already_visited", "logistics_question", "planning_to_visit", "travel_advice", "unrelated")
H3_TOURISM_LABELS = ("already_visited", "logistics_question", "planning_to_visit", "travel_advice")

EXTERNAL_CANDIDATES = (DATA_DIR / "external", REPO_ROOT.parent / "parquet_and_ggltrends", Path.home() / "parquet_and_ggltrends")
EXTERNAL_DIR = Path(os.getenv("EXTERNAL_DIR", next((p for p in EXTERNAL_CANDIDATES if p.exists()), EXTERNAL_CANDIDATES[-1])))
TRENDS_FILES = {
    "chernobyl_tour": "trends_2018_2019/trends_chernobyl_tour.csv",
    "dubrovnik": "trends_2018_2019/trends_dubrovnik.csv",
    "dubrovnik_got": "trends_2018_2019/trends_dubrovnik_got.csv",
}
TRENDS_CASE = {"chernobyl_tour": "chernobyl", "dubrovnik": "dubrovnik", "dubrovnik_got": "dubrovnik"}
DAZV_FILE = "official/dazv_visitors_monthly.csv"
DAZV_ALT_FILE = "official/dazv_visitors_monthly_chart2017_2021.csv"
H4_BLOCK_WEEKS = 4
H4_BOOTSTRAP = 2000
H4_DUBROVNIK_CONTROL_CITIES = ("Zadar", "Pula", "Poreč", "Rovinj", "Medulin")

WIKI_FILE = "wikipedia/pageviews_en_daily.csv"
WIKI_START = "20150701"
WIKI_END = "20191231"
WIKI_ARTICLES = {
    "chernobyl": ("Chernobyl_disaster", "Pripyat", "Chernobyl_Exclusion_Zone", "Valery_Legasov", "Chernobyl_(miniseries)"),
    "ukraine": ("Lviv", "Kiev", "Odessa"),
    "dubrovnik": ("Dubrovnik", "Game_of_Thrones_(season_8)", "Split,_Croatia", "Kotor"),
    "control": ("Kraków", "Prague", "Budapest"),
}
WIKI_NO_TITLE_CHECK = ("Chernobyl_(miniseries)", "Game_of_Thrones_(season_8)")
WIKI_USER_AGENT = "reddit-tourism-research/1.0 (NaUKMA student project; a.shehynskyi@ukma.edu.ua)"
CHERNOBYL_EPISODES = ("2019-05-06", "2019-05-13", "2019-05-20", "2019-05-27", "2019-06-03")
GOT_S8_EPISODES = ("2019-04-14", "2019-04-21", "2019-04-28", "2019-05-05", "2019-05-12", "2019-05-19")
WIKI_NEWS_DATES = (
    "2016-04-26", "2017-04-26", "2018-04-26", "2019-04-26",
    ("2018-11-25", "2018-12-26"), ("2019-01-05", "2019-01-06"),
    "2019-03-31", "2019-04-21", "2019-05-20", "2019-07-10", ("2019-09-24", "2019-12-31"),
)


def pseudonym(author):
    return hashlib.sha256(str(author).encode("utf-8")).hexdigest()[:12]

PLACEBO_LOOKBACK_DAYS = 31
PLACEBO_HORIZON_DAYS = 60
PLACEBO_COHORTS = {
    "got": ("gameofthrones",),
    "chernobyl_place": ("chernobyl",),
}
PLACEBO_WINDOWS = {
    ("got", 2018): ("2018-06-01", "2018-09-01", "2018-10-31"),
    ("got", 2019): ("2019-04-14", "2019-09-01", "2019-10-31"),
    ("chernobyl_place", 2018): ("2018-06-01", "2018-09-01", "2018-10-31"),
    ("chernobyl_place", 2019): ("2019-05-06", "2019-09-01", "2019-10-31"),
}
PLACEBO_CALENDAR_CHECK_2019 = ("2019-06-01", "2019-09-01", "2019-10-31")
