from  utils.metrics import evaluate


def run_naive(train_dataset, test_dataset, stock_name, target="close"):
    col = f"{stock_name}_{target}"

    # Fechamentos reais do período de teste.
    real = test_dataset[col].astype(float)

    # Para prever o primeiro pregão do teste, usamos o último preço do treino.
    ultimo_treino = float(train_dataset[col].iloc[-1])

    #para os outros pregões, pegar o fechamento real do pregão anterior.
    ontem = real.shift(1, fill_value=ultimo_treino)
    previsto = ontem.copy()

    metricas = evaluate(f"Naive {stock_name}", real, ontem, previsto)

    return {
        "stock": stock_name,
        "real": real,
        "ontem": ontem,
        "predictions": previsto,
        **metricas,
    }