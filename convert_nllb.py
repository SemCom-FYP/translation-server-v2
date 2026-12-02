# coding: utf-8
"""
Convert NLLB-200 to CTranslate2 (int8).

ctranslate2 4.4.0 reads `embed_scale` from the encoder and decoder, but
transformers 4.51.3 keeps it on their embedding layer. This copies it across,
then runs the normal converter.
"""

import sys

from ctranslate2.converters import TransformersConverter


class Converter(TransformersConverter):
    def load_model(self, model_class, model_name_or_path, **kwargs):
        model = super().load_model(model_class, model_name_or_path, **kwargs)
        for part in (model.model.encoder, model.model.decoder):
            if not hasattr(part, "embed_scale"):
                part.embed_scale = part.embed_tokens.embed_scale
        return model


if __name__ == "__main__":
    model, output = sys.argv[1], sys.argv[2]
    Converter(model).convert(output, quantization="int8")
    print("converted to", output)
