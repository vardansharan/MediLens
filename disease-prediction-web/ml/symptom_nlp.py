"""Natural-language symptom extraction and normalization onto the 132 dataset features.

Combines:
1. Negation-aware clause segmentation.
2. Layperson-to-clinical phrase & synonym lexicon mapped strictly to the real 132 dataset columns.
3. Scikit-learn word + character n-gram TF-IDF cosine similarity for typos and free-form phrasing.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Layperson phrases / synonyms mapped to exact dataset symptom IDs.
SYMPTOM_ALIASES: dict[str, list[str]] = {
    "itching": ["itch", "itchy", "itchy skin", "scratching", "pruritus"],
    "skin_rash": ["rash", "rashes", "red rash", "skin breakout", "hives", "skin irritation"],
    "nodal_skin_eruptions": ["skin bumps", "lumps on skin", "skin nodules", "raised bumps"],
    "continuous_sneezing": ["sneezing", "cant stop sneezing", "frequent sneezing", "sneeze"],
    "shivering": ["shiver", "trembling", "shaking from cold"],
    "chills": ["chilly", "feeling cold", "rigors", "cold chills"],
    "joint_pain": ["ache in joints", "sore joints", "painful joints", "arthralgia"],
    "stomach_pain": ["stomach ache", "tummy ache", "tummy pain", "gastric pain", "stomach cramps"],
    "acidity": ["acid reflux", "heartburn", "sour stomach", "hyperacidity"],
    "ulcers_on_tongue": ["tongue ulcer", "mouth sore", "canker sore", "sore on tongue"],
    "muscle_wasting": ["muscle loss", "shrinking muscles", "muscle atrophy"],
    "vomiting": ["throwing up", "puking", "puke", "emesis", "vomit", "vomitting"],
    "burning_micturition": ["burning urination", "burning when peeing", "painful urination", "burning pee"],
    "spotting_ urination": ["spotting urine", "blood drops in urine", "spotting when urinating"],
    "fatigue": ["tired", "tiredness", "exhausted", "exhaustion", "low energy", "worn out"],
    "weight_gain": ["gaining weight", "put on weight", "weight increase"],
    "anxiety": ["anxious", "nervousness", "panic", "worried"],
    "cold_hands_and_feets": ["cold hands", "cold feet", "cold extremities", "freezing hands and feet"],
    "mood_swings": ["mood changes", "emotional ups and downs", "irritable mood"],
    "weight_loss": ["losing weight", "unexplained weight loss", "dropped weight"],
    "restlessness": ["restless", "cant sit still", "agitated"],
    "lethargy": ["lethargic", "sluggish", "drowsy", "no energy"],
    "patches_in_throat": ["white patches in throat", "throat spots", "throat patches"],
    "irregular_sugar_level": ["blood sugar swings", "high blood sugar", "low blood sugar", "fluctuating glucose"],
    "cough": ["coughing", "dry cough", "wet cough", "persistent cough"],
    "high_fever": ["high temperature", "fever", "febrile", "burning up", "high fever"],
    "sunken_eyes": ["hollow eyes", "eyes look sunken"],
    "breathlessness": ["shortness of breath", "trouble breathing", "hard to breathe", "cant breathe", "short of breath", "wheezing", "dyspnea"],
    "sweating": ["sweat", "sweaty", "night sweats", "excessive sweating", "perspiration"],
    "dehydration": ["dehydrated", "very thirsty", "dry mouth from fluid loss"],
    "indigestion": ["upset stomach", "dyspepsia", "trouble digesting"],
    "headache": ["head hurts", "head pain", "migraine", "throbbing head", "head ache"],
    "yellowish_skin": ["yellow skin", "jaundice", "skin turned yellow"],
    "dark_urine": ["dark pee", "brown urine", "tea colored urine"],
    "nausea": ["nauseous", "feel like throwing up", "queasy", "sick to stomach"],
    "loss_of_appetite": ["no appetite", "dont want to eat", "not hungry", "poor appetite", "anorexia"],
    "pain_behind_the_eyes": ["eye socket pain", "ache behind eyes", "retro orbital pain"],
    "back_pain": ["backache", "lower back pain", "upper back pain", "sore back"],
    "constipation": ["constipated", "hard stool", "cant poop", "trouble passing stool"],
    "abdominal_pain": ["abdomen pain", "lower belly ache", "pain in abdomen", "cramping abdomen"],
    "diarrhoea": ["diarrhea", "loose motion", "loose stools", "watery stool", "runny stool"],
    "mild_fever": ["slight fever", "low grade fever", "warm forehead", "mild temperature"],
    "yellow_urine": ["bright yellow pee", "yellow pee"],
    "yellowing_of_eyes": ["yellow eyes", "yellow sclera", "eyes turned yellow"],
    "acute_liver_failure": ["liver failure", "severe liver dysfunction"],
    "fluid_overload": ["water retention", "fluid retention", "body swelling from fluid"],
    "swelling_of_stomach": ["bloated stomach", "swollen belly", "abdominal bloating"],
    "swelled_lymph_nodes": ["swollen glands", "swollen lymph nodes", "lumps in neck"],
    "malaise": ["generally unwell", "feeling sick", "body discomfort"],
    "blurred_and_distorted_vision": ["blurry vision", "blurred vision", "fuzzy sight", "cant see clearly"],
    "phlegm": ["mucus", "sputum", "chest mucus", "coughing up mucus"],
    "throat_irritation": ["sore throat", "scratchy throat", "throat pain", "itchy throat"],
    "redness_of_eyes": ["red eyes", "pink eye", "bloodshot eyes"],
    "sinus_pressure": ["sinus pain", "pressure in face", "sinus headache"],
    "runny_nose": ["running nose", "dripping nose", "nasal discharge", "rhinorrhea"],
    "congestion": ["stuffy nose", "blocked nose", "nasal congestion", "plugged nose"],
    "chest_pain": ["pain in chest", "chest tightness", "chest ache", "angina"],
    "weakness_in_limbs": ["weak arms", "weak legs", "limb weakness"],
    "fast_heart_rate": ["racing heart", "rapid heartbeat", "tachycardia", "high pulse"],
    "pain_during_bowel_movements": ["painful pooping", "hurts to pass stool"],
    "pain_in_anal_region": ["anal pain", "rectal pain", "pain around anus"],
    "bloody_stool": ["blood in stool", "blood in poop", "rectal bleeding"],
    "irritation_in_anus": ["itchy anus", "anal irritation"],
    "neck_pain": ["sore neck", "neck ache", "pain in neck"],
    "dizziness": ["dizzy", "lightheaded", "woozy", "feeling faint"],
    "cramps": ["muscle cramps", "leg cramps", "charley horse"],
    "bruising": ["easy bruising", "bruises easily", "bruise"],
    "obesity": ["obese", "overweight"],
    "swollen_legs": ["leg swelling", "puffy legs", "swollen ankles"],
    "swollen_blood_vessels": ["bulging veins", "swollen veins"],
    "puffy_face_and_eyes": ["puffy face", "swollen face", "swollen eyes"],
    "enlarged_thyroid": ["goiter", "swollen thyroid", "neck swelling thyroid"],
    "brittle_nails": ["weak nails", "cracking nails", "fragile nails"],
    "swollen_extremeties": ["swollen hands and feet", "swollen fingers and toes"],
    "excessive_hunger": ["always hungry", "extreme hunger", "polyphagia"],
    "extra_marital_contacts": ["unprotected sexual contact", "multiple sexual partners"],
    "drying_and_tingling_lips": ["dry tingling lips", "numb chapped lips"],
    "slurred_speech": ["trouble speaking", "slurring words", "garbled speech"],
    "knee_pain": ["sore knee", "pain in knees", "knee ache"],
    "hip_joint_pain": ["hip pain", "sore hip"],
    "muscle_weakness": ["weak muscles", "loss of muscle strength"],
    "stiff_neck": ["neck stiffness", "cant turn neck"],
    "swelling_joints": ["swollen joints", "puffy joints"],
    "movement_stiffness": ["stiff body", "stiff joints", "hard to move"],
    "spinning_movements": ["vertigo", "room spinning", "everything spinning"],
    "loss_of_balance": ["losing balance", "unbalanced", "falling over"],
    "unsteadiness": ["unsteady", "wobbly", "shaky walking"],
    "weakness_of_one_body_side": ["one sided weakness", "weakness on one side", "half body weak"],
    "loss_of_smell": ["cant smell", "no sense of smell", "anosmia"],
    "bladder_discomfort": ["bladder pain", "pelvic pressure", "ache in bladder"],
    "foul_smell_of urine": ["smelly urine", "bad smelling pee", "foul urine odor"],
    "continuous_feel_of_urine": ["constant urge to pee", "urgency to urinate", "always feel like peeing"],
    "passage_of_gases": ["farting", "flatulence", "excess gas", "passing gas"],
    "internal_itching": ["itching inside", "internal itch"],
    "toxic_look_(typhos)": ["severely ill appearance", "toxic look"],
    "depression": ["depressed", "sadness", "low mood", "hopeless"],
    "irritability": ["irritable", "easily annoyed", "short temper"],
    "muscle_pain": ["body ache", "body aches", "sore muscles", "myalgia", "muscles hurt"],
    "altered_sensorium": ["confusion", "disoriented", "mental fog"],
    "red_spots_over_body": ["red dots on skin", "red spots", "petechiae"],
    "belly_pain": ["belly ache", "pain in belly"],
    "abnormal_menstruation": ["irregular periods", "missed period", "heavy period"],
    "dischromic _patches": ["discolored skin patches", "pale skin patches", "skin discoloration"],
    "watering_from_eyes": ["watery eyes", "teary eyes", "eyes watering"],
    "increased_appetite": ["eating more", "increased hunger"],
    "polyuria": ["frequent urination", "peeing a lot", "urinating often"],
    "family_history": ["runs in family", "genetic history"],
    "mucoid_sputum": ["thick white phlegm", "mucoid sputum"],
    "rusty_sputum": ["rust colored phlegm", "brownish sputum"],
    "lack_of_concentration": ["trouble focusing", "cant concentrate", "brain fog"],
    "visual_disturbances": ["vision changes", "flashes in vision", "spots in vision"],
    "receiving_blood_transfusion": ["had blood transfusion", "blood transfusion"],
    "receiving_unsterile_injections": ["unsterile needle", "unsterile injection"],
    "coma": ["unconscious", "unresponsive", "coma"],
    "stomach_bleeding": ["gastrointestinal bleeding", "bleeding in stomach"],
    "distention_of_abdomen": ["distended belly", "swollen abdomen"],
    "history_of_alcohol_consumption": ["drinks alcohol", "heavy alcohol use"],
    "fluid_overload.1": ["fluid retention", "edema"],
    "blood_in_sputum": ["coughing up blood", "blood in phlegm", "hemoptysis"],
    "prominent_veins_on_calf": ["varicose veins", "bulging calf veins"],
    "palpitations": ["heart fluttering", "pounding heart", "heart palpitations"],
    "painful_walking": ["hurts to walk", "pain when walking"],
    "pus_filled_pimples": ["pus pimples", "pustules", "whiteheads"],
    "blackheads": ["black heads", "clogged pores"],
    "scurring": ["skin crusting", "scarring", "scabbing"],
    "skin_peeling": ["peeling skin", "flaking skin"],
    "silver_like_dusting": ["silvery scales", "flaky silver skin"],
    "small_dents_in_nails": ["pitted nails", "nail dents"],
    "inflammatory_nails": ["swollen nail beds", "red inflamed nails"],
    "blister": ["blisters", "fluid filled bumps"],
    "red_sore_around_nose": ["sores around nose", "redness around nostrils"],
    "yellow_crust_ooze": ["oozing yellow crust", "yellow scabs"],
}

NEGATION_RE = re.compile(
    r"^\s*(?:no|not|without|never|denies|don't have|do not have|dont have|haven't had|have not had)\b",
    re.IGNORECASE,
)

FILLER_PREFIX_RE = re.compile(
    r"^\s*(?:i have been having|i have had|i am having|i'm having|i have|i've got|i feel|feeling|experiencing|suffering from|got|having|with|since yesterday|for \d+ days?)\b[\s,:-]*",
    re.IGNORECASE,
)

CLAUSE_SPLIT_RE = re.compile(r"(?:[,;\n\.]+|\band\b|\balso\b|\bplus\b|\bwith\b|&)", re.IGNORECASE)


def _normalize_text(text: str) -> str:
    text = text.lower().replace("_", " ").replace("-", " ")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


@dataclass
class SymptomMatch:
    symptom_id: str
    label: str
    score: float
    matched_via: str


class SymptomExtractor:
    """Maps free-form patient symptom text to the 132 trained dataset symptom IDs."""

    def __init__(self, symptoms_catalog: list[dict[str, Any]]) -> None:
        self.catalog = symptoms_catalog
        self.by_id = {s["id"]: s for s in symptoms_catalog}
        self.phrase_to_ids: list[tuple[str, str]] = []
        self.doc_texts: list[str] = []
        self.doc_ids: list[str] = []

        for s in symptoms_catalog:
            sid = s["id"]
            label_norm = _normalize_text(s["label"])
            aliases = [_normalize_text(a) for a in SYMPTOM_ALIASES.get(sid, [])]
            all_phrases = [label_norm, *[a for a in aliases if a]]

            for p in all_phrases:
                self.phrase_to_ids.append((p, sid))

            combined_doc = " | ".join(all_phrases)
            self.doc_texts.append(combined_doc)
            self.doc_ids.append(sid)

        # Sort longer phrases first for greedy phrase detection
        self.phrase_to_ids.sort(key=lambda pair: -len(pair[0]))

        self.word_vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)
        self.word_matrix = self.word_vec.fit_transform(self.doc_texts)
        self.char_matrix = self.char_vec.fit_transform(self.doc_texts)

    def _score_phrase(self, query: str) -> list[tuple[str, float, str]]:
        norm_q = _normalize_text(query)
        if not norm_q or len(norm_q) < 2:
            return []

        scores: dict[str, tuple[float, str]] = {}

        # 1. Exact or substring phrase matches against clinical labels + layperson aliases
        for phrase, sid in self.phrase_to_ids:
            if norm_q == phrase:
                prev = scores.get(sid, (0.0, ""))[0]
                if 1.0 > prev:
                    scores[sid] = (1.0, "exact")
            elif len(phrase) >= 4 and re.search(rf"\b{re.escape(phrase)}\b", norm_q):
                prev = scores.get(sid, (0.0, ""))[0]
                if 0.94 > prev:
                    scores[sid] = (0.94, "phrase")
            elif len(norm_q) >= 4 and re.search(rf"\b{re.escape(norm_q)}\b", phrase):
                # Partial query like "fever" matching "high fever" / "mild fever"
                ratio = 0.72 + 0.18 * (len(norm_q) / max(len(phrase), 1))
                prev = scores.get(sid, (0.0, ""))[0]
                if ratio > prev:
                    scores[sid] = (round(ratio, 3), "partial")

        # 2. TF-IDF word + character similarity (handles typos and paraphrasing)
        w_sim = cosine_similarity(self.word_vec.transform([norm_q]), self.word_matrix)[0]
        c_sim = cosine_similarity(self.char_vec.transform([norm_q]), self.char_matrix)[0]
        blended = 0.55 * w_sim + 0.45 * c_sim

        for idx, sim_val in enumerate(blended):
            if sim_val >= 0.28:
                sid = self.doc_ids[idx]
                prev = scores.get(sid, (0.0, ""))[0]
                if float(sim_val) > prev:
                    scores[sid] = (round(float(sim_val), 3), "similarity")

        # 3. Sequence similarity against individual labels/aliases for spelling typos (e.g. "headche")
        if len(norm_q) >= 4:
            for phrase, sid in self.phrase_to_ids:
                if abs(len(phrase) - len(norm_q)) > 5:
                    continue
                seq_ratio = difflib.SequenceMatcher(None, norm_q, phrase).ratio()
                if seq_ratio >= 0.78:
                    scaled = round(0.75 * seq_ratio, 3)
                    prev = scores.get(sid, (0.0, ""))[0]
                    if scaled > prev:
                        scores[sid] = (scaled, "fuzzy")

        ranked = sorted(
            [(sid, sc, via) for sid, (sc, via) in scores.items()],
            key=lambda item: (-item[1], item[0]),
        )
        return ranked

    def suggest(self, query: str, limit: int = 6) -> list[dict[str, Any]]:
        """Return top matching clinical symptoms for autocomplete as the patient types."""
        ranked = self._score_phrase(query)[:limit]
        return [
            {
                "id": sid,
                "label": self.by_id[sid]["label"],
                "category": self.by_id[sid]["category"],
                "severity": self.by_id[sid]["severity"],
                "confidence": round(min(1.0, score) * 100, 1),
                "matched_via": via,
            }
            for sid, score, via in ranked
        ]

    def _extract_embedded_phrases(self, norm_clause: str) -> list[tuple[str, float, str]]:
        """Find one or more non-overlapping exact clinical/alias phrases inside a clause."""
        hits: list[tuple[str, float, str]] = []
        occupied: list[tuple[int, int]] = []

        for phrase, sid in self.phrase_to_ids:
            if len(phrase) < 3:
                continue
            for m in re.finditer(rf"\b{re.escape(phrase)}\b", norm_clause):
                start, end = m.span()
                if any(not (end <= o_start or start >= o_end) for o_start, o_end in occupied):
                    continue
                occupied.append((start, end))
                score = 1.0 if norm_clause == phrase else 0.95
                via = "exact" if norm_clause == phrase else "phrase"
                hits.append((sid, score, via))
        return hits

    def extract(self, text: str) -> dict[str, Any]:
        """Extract active symptoms, negated clauses, and unrecognized clauses from patient text."""
        raw_clauses = [c.strip() for c in CLAUSE_SPLIT_RE.split(text or "") if c and c.strip()]
        extracted: dict[str, dict[str, Any]] = {}
        negated: list[dict[str, Any]] = []
        unrecognized: list[dict[str, Any]] = []

        for raw_clause in raw_clauses:
            is_negated = bool(NEGATION_RE.match(raw_clause))
            cleaned = NEGATION_RE.sub("", raw_clause).strip()
            for _ in range(3):
                next_cleaned = FILLER_PREFIX_RE.sub("", cleaned).strip()
                if next_cleaned == cleaned:
                    break
                cleaned = next_cleaned

            norm_cleaned = _normalize_text(cleaned)
            if not norm_cleaned or len(norm_cleaned) < 2:
                continue

            # 1. Try extracting one or more direct clinical/alias phrases in the clause
            matches = self._extract_embedded_phrases(norm_cleaned)

            # 2. Fall back to fuzzy/TF-IDF similarity for typos or paraphrased descriptions
            if not matches:
                ranked = self._score_phrase(cleaned)
                if ranked and ranked[0][1] >= 0.42:
                    matches = [ranked[0]]

            if not matches:
                suggestions = self.suggest(cleaned, limit=3)
                unrecognized.append({
                    "phrase": raw_clause,
                    "suggestions": suggestions,
                })
                continue

            for sid, score, via in matches:
                if norm_cleaned == "fever":
                    sid = "high_fever"

                if is_negated:
                    negated.append({
                        "phrase": raw_clause,
                        "symptom_id": sid,
                        "label": self.by_id[sid]["label"],
                    })
                    continue

                existing = extracted.get(sid)
                if not existing or score > existing["confidence_score"]:
                    extracted[sid] = {
                        "id": sid,
                        "label": self.by_id[sid]["label"],
                        "category": self.by_id[sid]["category"],
                        "severity": self.by_id[sid]["severity"],
                        "input_phrase": raw_clause,
                        "confidence_score": round(min(1.0, score), 3),
                        "confidence_pct": round(min(1.0, score) * 100, 1),
                        "matched_via": via,
                    }

        return {
            "extracted_symptoms": list(extracted.values()),
            "negated_symptoms": negated,
            "unrecognized_phrases": unrecognized,
        }
