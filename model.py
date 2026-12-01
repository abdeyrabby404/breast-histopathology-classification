import tensorflow as tf

def _application_backbone(model_name, image_size, use_imagenet):
    weights = "imagenet" if use_imagenet else None
    input_shape = (image_size, image_size, 3)
    model_name = model_name.lower()
    if model_name == "efficientnetv2s":
        base = tf.keras.applications.EfficientNetV2S(include_top=False, weights=weights, input_shape=input_shape)
        preprocess_kind = "internal_255"
    elif model_name == "densenet121":
        base = tf.keras.applications.DenseNet121(include_top=False, weights=weights, input_shape=input_shape)
        preprocess_kind = "densenet"
    else:
        raise ValueError(model_name)
    backbone = tf.keras.Model(base.input, base.output, name="backbone")
    return backbone, preprocess_kind

def build_classifier(model_name, image_size, dropout, use_imagenet):
    inputs = tf.keras.Input(shape=(image_size, image_size, 3), name="image")
    x = tf.keras.layers.Rescaling(255.0, name="scale_to_255")(inputs)
    backbone, preprocess_kind = _application_backbone(model_name, image_size, use_imagenet)
    if preprocess_kind == "densenet":
        x = tf.keras.layers.Lambda(tf.keras.applications.densenet.preprocess_input, name="application_preprocess")(x)
    x = backbone(x)
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.BatchNormalization(name="head_batch_norm")(x)
    x = tf.keras.layers.Dropout(dropout, name="head_dropout")(x)
    outputs = tf.keras.layers.Dense(2, activation="softmax", dtype="float32", name="predictions")(x)
    model = tf.keras.Model(inputs, outputs, name=f"{model_name}_classifier")
    return model, backbone
