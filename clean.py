def clean_data(data):
    data = data.sort_index()
    data = data.dropna(how="all").dropna(axis=1, how="all")
    data = data.ffill().dropna(how="any")

    if data.empty or data.shape[1] < 2:
        raise ValueError(f"Données insuffisantes après nettoyage : shape={data.shape}")

    return data