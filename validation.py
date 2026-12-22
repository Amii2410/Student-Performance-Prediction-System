# Student input validation

FEATURE_RANGES = {
    "Hours Studied": (1, 9),
    "Previous Scores": (40, 99),
    "Extracurricular Activities": (0, 1),
    "Sleep Hours": (4, 9),
    "Sample Question Papers Practiced": (0, 9)
}


def validate_student_input(data):

    if not isinstance(data, dict):
        raise ValueError("Input must be a JSON object.")

    errors = []

    # Check for missing fields
    for feature in FEATURE_RANGES:
        if feature not in data:
            errors.append(f"{feature} is missing.")

    # Check for unexpected fields
    for feature in data:
        if feature not in FEATURE_RANGES:
            errors.append(f"Unexpected field: {feature}")

    # Validate data types and ranges
    for feature, (minimum, maximum) in FEATURE_RANGES.items():

        if feature not in data:
            continue

        value = data[feature]

        if type(value) is not int:
            errors.append(
                f"{feature} must be an integer."
            )
            continue

        if not minimum <= value <= maximum:
            errors.append(
                f"{feature} must be between "
                f"{minimum} and {maximum}."
            )

    if errors:
        raise ValueError("\n".join(errors))

    return {
        feature: data[feature]
        for feature in FEATURE_RANGES
    }