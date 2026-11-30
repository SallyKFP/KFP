def format_patient_parent_label(patient_name: str, parent_name: str) -> str:
    patient = " ".join(patient_name.split())
    parent = " ".join(parent_name.split())
    if not patient or not parent:
        raise ValueError("Both patient and parent/guardian names are required.")
    return f"{patient} ({parent})"
