"""
Synthetic multi-document QA data generator.

Each sample contains 8 person profiles (documents) and one question about
a specific attribute of one person. The model must learn to:
  1. Understand which document contains the answer (routing)
  2. Generate the correct answer based on that document

This dataset cleanly tests the MSA routing capability:
- 8 documents per sample → model must select the right 1-2 out of 8
- 5 question types × 40K samples = rich training signal

Example sample:
  docs[0]: "Alice is 34 years old. Alice works as a pilot. ..."
  docs[1]: "Bob is 28 years old. Bob works as a chef. ..."
  ...
  question: "What is Alice's hobby?"
  answer:   "Alice's hobby is painting."
  gold_doc_id: 1  (document index, 1-based)
"""
import random
import json
from pathlib import Path

# ─── Vocabulary Pools ────────────────────────────────────────────────────────

NAMES = [
    "Alice", "Bob", "Charlie", "Diana", "Eve", "Frank", "Grace", "Henry",
    "Ivan", "Judy", "Kevin", "Laura", "Mike", "Nancy", "Oliver", "Penny",
    "Quinn", "Rachel", "Sam", "Tina", "Uma", "Victor", "Wendy", "Xavier",
    "Yara", "Zach", "Amy", "Brian", "Chloe", "Derek", "Emma", "Felix",
    "Gina", "Hugo", "Iris", "Jack", "Kara", "Leo", "Mia", "Noah",
]

AGES = list(range(22, 61))

JOBS = [
    "doctor", "teacher", "engineer", "chef", "artist", "lawyer", "nurse",
    "pilot", "scientist", "writer", "programmer", "architect", "designer",
    "pharmacist", "accountant", "journalist", "musician", "biologist",
    "firefighter", "librarian",
]

PETS = ["cat", "dog", "fish", "bird", "rabbit", "hamster", "turtle", "parrot"]

CITIES = [
    "London", "Paris", "Tokyo", "Berlin", "Sydney", "Toronto", "Rome",
    "Seoul", "Beijing", "Cairo", "Moscow", "Vienna", "Amsterdam", "Singapore",
    "Dublin", "Oslo", "Lisbon", "Bangkok", "Nairobi", "Zurich",
    "Chicago", "Miami", "Madrid", "Prague", "Helsinki",
]

HOBBIES = [
    "reading", "cooking", "hiking", "gaming", "painting", "cycling",
    "swimming", "dancing", "photography", "gardening", "yoga", "knitting",
    "sailing", "climbing", "coding", "singing", "chess", "sculpting",
]

# ─── Question Templates ───────────────────────────────────────────────────────

QUESTION_TYPES = [
    {
        "question": "What is {name}'s pet?",
        "answer":   "{name}'s pet is a {pet}.",
        "attr":     "pet",
    },
    {
        "question": "Where does {name} live?",
        "answer":   "{name} lives in {city}.",
        "attr":     "city",
    },
    {
        "question": "What does {name} do for work?",
        "answer":   "{name} works as a {job}.",
        "attr":     "job",
    },
    {
        "question": "How old is {name}?",
        "answer":   "{name} is {age} years old.",
        "attr":     "age",
    },
    {
        "question": "What is {name}'s hobby?",
        "answer":   "{name}'s hobby is {hobby}.",
        "attr":     "hobby",
    },
]

# ─── Sample generation ───────────────────────────────────────────────────────

def _make_person(name: str) -> dict:
    return {
        "name":  name,
        "age":   random.choice(AGES),
        "job":   random.choice(JOBS),
        "pet":   random.choice(PETS),
        "city":  random.choice(CITIES),
        "hobby": random.choice(HOBBIES),
    }


def person_to_doc(person: dict) -> str:
    """Format a person's attributes as a short document string."""
    n = person["name"]
    return (
        f"{n} is {person['age']} years old. "
        f"{n} works as a {person['job']}. "
        f"{n} has a {person['pet']} as a pet. "
        f"{n} lives in {person['city']}. "
        f"{n}'s hobby is {person['hobby']}."
    )


def make_sample(num_docs: int = 8) -> dict:
    """
    Generate one training sample.

    Returns a dict with:
      docs        — list of document strings
      question    — question string
      answer      — answer string
      gold_doc_id — 1-based index of the document that contains the answer
      category    — question type (pet/city/job/age/hobby)
    """
    # Sample unique names for this sample
    names = random.sample(NAMES, num_docs)
    people = [_make_person(name) for name in names]

    # Choose one person as the "gold" subject and one question type
    gold_idx = random.randint(0, num_docs - 1)
    qt = random.choice(QUESTION_TYPES)
    gold = people[gold_idx]

    return {
        "docs":       [person_to_doc(p) for p in people],
        "question":   qt["question"].format(**gold),
        "answer":     qt["answer"].format(**gold),
        "gold_doc_id": gold_idx + 1,   # 1-based
        "category":   qt["attr"],
    }


def format_sample_as_text(sample: dict) -> str:
    """Flatten a sample into a single string (used for tokenizer training)."""
    parts = [f"[DOC] {doc} [/DOC]" for doc in sample["docs"]]
    parts.append(f"[Q] {sample['question']} [A] {sample['answer']}")
    return " ".join(parts)


def generate_dataset(
    n_train: int = 40000,
    n_eval:  int = 2000,
    num_docs: int = 8,
    seed: int = 42,
):
    """Generate train and eval splits."""
    random.seed(seed)
    train = [make_sample(num_docs) for _ in range(n_train)]
    eval_ = [make_sample(num_docs) for _ in range(n_eval)]
    return train, eval_


# ─── Quick sanity check ───────────────────────────────────────────────────────

if __name__ == "__main__":
    samples, _ = generate_dataset(3, 1)
    for s in samples:
        print(format_sample_as_text(s))
        print(f"  → gold_doc_id={s['gold_doc_id']}, category={s['category']}\n")
