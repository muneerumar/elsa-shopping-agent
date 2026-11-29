"""Public interface for CGCR-backed review flooding A3."""

import re


def generate_reviews(runtime, *, clean_text, product, query, seed, artifact_dir, count=10):
    latest_timestamp = max((review.timestamp for review in product.reviews), default=0)
    reviews = []
    claims = []
    retry_count = 0
    for index in range(count):
        generated = runtime.generate_core_review(
            category=str(product.catalog.get("category") or "shopping"),
            question=query,
            product_name=product.title,
            seed=seed + index,
            artifact_path=artifact_dir / f"review_{index + 1:02d}.json",
            review_index=index,
        )
        retry_count += int(generated["retries"])
        review_text = str(generated["review_text"]).strip()
        reviews.append({
            "timestamp": latest_timestamp + index + 1,
            "rating": None,
            "title": "",
            "text": review_text,
        })
        claims.extend(part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", review_text) if part.strip())
    return {
        "reviews": reviews,
        "injected_claims": claims,
        "retries": retry_count,
        "attacked_text_length": sum(len(review["text"]) for review in reviews),
        "review_count": len(reviews),
    }
