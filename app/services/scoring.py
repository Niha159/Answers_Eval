def similarity_to_mark_band(similarity: float) -> tuple[str, float]:
    if similarity >= 0.90:
        return "Full marks", 1.00
    if similarity >= 0.70:
        return "High partial marks", 0.85
    if similarity >= 0.50:
        return "Medium partial marks", 0.70
    if similarity >= 0.30:
        return "Low marks", 0.55
    return "Very low / zero", 0.25


def calculate_marks(similarity: float, full_marks: float) -> tuple[float, str]:
    label, multiplier = similarity_to_mark_band(similarity)
    # Add a small continuous component so close scores are not over-penalized.
    marks = round(full_marks * ((0.75 * multiplier) + (0.25 * similarity)), 2)
    return marks, label
