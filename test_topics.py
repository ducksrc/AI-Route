"""
Topic detection test — Phase 6 + 7
Run: py test_topics.py
"""
import sys
sys.path.insert(0, "router")

from router.infer import RouterInference

r = RouterInference()

print("\n" + "="*60)
print("  TOPIC DETECTION TEST")
print("="*60)

# Topic 1: Flask conversation (should all group together)
flask_prompts = [
    "What is Flask?",
    "How do I add JWT to Flask?",
    "Flask vs FastAPI differences?",
]

# Topic 2: travel (should create a NEW topic)
travel_prompts = [
    "Book hotels in Japan",
    "Best flights to Tokyo",
]

# Topic 3: back to coding (may or may not match Flask topic)
coding_prompts = [
    "How do I use async in Python?",
    "What is a decorator in Python?",
]

all_prompts = [
    ("Flask", flask_prompts),
    ("Travel", travel_prompts),
    ("Python", coding_prompts),
]

for group_name, prompts in all_prompts:
    print(f"\n  -- {group_name} group --")
    for p in prompts:
        res = r.route(p)
        ctx = res["retrieved_context"]
        print(f"  Topic #{res['topic_id']} | {res['selected_model']:13} | {p}")
        if ctx:
            print(f"           Context: {ctx}")

print(f"\n  Total topics created: {len(r._topic_manager.topics)}")
for t in r._topic_manager.topics:
    print(f"    Topic #{t.id}: {len(t.messages)} messages — first: \"{t.messages[0][:50]}\"")
print()
