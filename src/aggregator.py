from collections import Counter

def aggregate(matches):
    topics = []

    for m in matches:
        metadata = m.get("metadata", {})
        topics.extend(metadata.get("topics", []))

    # Only return topics that appear in at least 40% of the retrieved results
    counts = Counter(topics)
    threshold = len(matches) * 0.4
    top_topics = [t for t, count in counts.items() if count >= threshold]

    # Fallback to the single most common if none meet the threshold
    if not top_topics and topics:
        top_topics = [counts.most_common(1)[0][0]]

    # 🚨 IMPORTANT: Do NOT return complexity anymore
    return top_topics, None


def get_context(matches):
    context = ""
    for i, m in enumerate(matches):
        metadata = m.get("metadata", {})
        context += f"Problem {i+1}:\n{metadata.get('text', '')}\n\n"
    return context.strip()