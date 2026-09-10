def deterministic_split(metadata, train_seed=123, val_test_seed=456):
    train = metadata.sample(frac=0.8, random_state=train_seed)
    rest = metadata.drop(train.index).reset_index(drop=True)
    val = rest.sample(frac=0.5, random_state=val_test_seed)
    test = rest.drop(val.index).reset_index(drop=True)
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )
