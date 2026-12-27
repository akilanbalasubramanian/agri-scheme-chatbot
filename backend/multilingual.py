"""
Cross-lingual query normalization and response-language instructions
for English, Tamil (தமிழ்), Tanglish, and Bilingual (Tamil + English) Q&A.
"""

import re
from typing import Dict, List, Literal

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

try:
    from backend.config import settings
except ImportError:
    from config import settings

DetectedLang = Literal["english", "tamil", "tanglish"]
ResponseLang = Literal["auto", "english", "tamil", "tanglish", "bilingual"]

# Common Tanglish words so pure-ASCII Tanglish queries never bypass translation
TANGLISH_CUES = {
    "nel", "nellu", "vidhai", "vithai", "maaniyam", "maniyam", "vivasayi",
    "vivasayam", "evlo", "evvalavu", "enna", "eppadi", "yaarai", "yaaru",
    "kidaikum", "kidaikkum", "pannanum", "pannalam", "thevai", "thittam",
    "thittangal", "irukka", "irukku", "sollunga", "sollu", "vanga", "vaanga",
    "neer", "paasanam", "uram", "poochi", "marundhu", "velaankazhagam",
    "uzhavar", "kadan", "kaapeedu", "bhoomi", "mann", "iyanthiram", "kalappai",
}

TAMIL_UNICODE_RE = re.compile(r"[\u0B80-\u0BFF]")


class TranslatedQuery(BaseModel):
    detected_language: DetectedLang = Field(
        ...,
        description="Language of the user's input: 'tamil' (Tamil script), 'tanglish' (Tamil written in English letters), or 'english'.",
    )
    english_search_query: str = Field(
        ...,
        description="Clear, standalone English search query optimized for Tamil Nadu paddy agricultural schemes (FAISS, BM25, and Knowledge Graph lookup).",
    )


TRANSLATE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a Tamil Nadu agricultural domain translator (Tamil / Tanglish / English). "
                "Given a farmer's question (and optional recent conversation history), do two things:\n"
                "1. Identify whether the latest question is 'tamil' (Tamil script), 'tanglish' (romanized Tamil), or 'english'.\n"
                "2. Rewrite the latest question into a concise, standalone English search query for retrieving "
                "Tamil Nadu paddy agricultural schemes, subsidies, eligibility, documents, and contact officers.\n"
                "Domain glossary hints: nel/நெல்=paddy, vidhai/விதை=seed, maaniyam/மானியம்=subsidy, "
                "vivasayi/உழவர்/விவசாயி=farmer, thittam/திட்டம்=scheme, sottu neer paasanam/சொட்டு நீர் பாசனம்=drip/micro irrigation, "
                "payir kaapeedu/பயிர் காப்பீடு=crop insurance, iyanthiram/வேளாண் இயந்திரம்=farm mechanization, "
                "uram/உரம்=fertilizer, uyir uram/உயிர் உரம்=bio-fertilizer."
            ),
        ),
        (
            "human",
            "Recent History:\n{history}\n\nLatest User Question:\n{question}",
        ),
    ]
)

LANGUAGE_INSTRUCTIONS: Dict[str, str] = {
    "english": (
        "Respond clearly in English."
    ),
    "tamil": (
        "Respond in natural, respectful, farmer-friendly Tamil (தமிழ் script). "
        "Keep official English scheme names, department acronyms, and exact rupee amounts/percentages accurate "
        "(you may include official English scheme names in parentheses for clarity, e.g., விதைப் பெருக்கத் திட்டம் (Seed Multiplication Scheme))."
    ),
    "tanglish": (
        "Respond in natural, friendly Tanglish (spoken Tamil written cleanly in English letters, e.g., "
        "'Paddy seed multiplication scheme-la 50% subsidy kidaikkum...'). Keep official scheme names, "
        "subsidy percentages, rupee amounts, and officer titles exact."
    ),
    "bilingual": (
        "Provide a clear bilingual response:\n"
        "1. First write the full farmer-friendly explanation in Tamil (தமிழ்).\n"
        "2. Then add a horizontal divider `---` followed by a concise English summary with exact scheme names, "
        "subsidy figures, eligibility, and contact officer."
    ),
}


class MultilingualHelper:
    def __init__(self) -> None:
        self.llm = ChatOpenAI(
            model=settings.chat_model,
            temperature=0
        )
        self.translate_chain = TRANSLATE_PROMPT | self.llm.with_structured_output(
            TranslatedQuery
        )

    @staticmethod
    def _looks_plain_english(text: str) -> bool:
        if TAMIL_UNICODE_RE.search(text):
            return False
        tokens = set(re.findall(r"[a-z]+", text.lower()))
        if tokens & TANGLISH_CUES:
            return False
        return True

    def prepare_query(
        self,
        question: str,
        chat_history: List[Dict[str, str]] | None = None,
    ) -> Dict[str, str]:
        """Detect input language and return an English query for FAISS/BM25/KG retrieval."""
        # Fast path: single-turn plain English skips an extra LLM round-trip
        if not chat_history and self._looks_plain_english(question):
            return {
                "detected_language": "english",
                "english_query": question.strip(),
            }

        history_str = "None"
        if chat_history:
            history_str = "\n".join(
                f"{m.get('role', 'user').capitalize()}: {m.get('content', '')}"
                for m in chat_history[-4:]
            )

        try:
            res: TranslatedQuery = self.translate_chain.invoke(
                {"history": history_str, "question": question}
            )
            return {
                "detected_language": res.detected_language,
                "english_query": res.english_search_query.strip() or question.strip(),
            }
        except Exception as exc:
            print(f"[MULTILINGUAL WARN] Translation fallback triggered: {exc}")
            fallback_lang = "tamil" if TAMIL_UNICODE_RE.search(question) else "english"
            return {
                "detected_language": fallback_lang,
                "english_query": question.strip(),
            }

    @staticmethod
    def resolve_response_language(
        requested: str, detected: str
    ) -> tuple[str, str]:
        """Return (effective_language_code, prompt_instruction)."""
        req = (requested or "auto").strip().lower()
        effective = detected if req == "auto" else req
        if effective not in LANGUAGE_INSTRUCTIONS:
            effective = "english"
        return effective, LANGUAGE_INSTRUCTIONS[effective]