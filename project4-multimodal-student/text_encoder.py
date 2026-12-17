import numpy as np
from image_encoder import LayerNorm, TransformerBlock


class TextEncoder:
    def __init__(self, weights):
        self.embedding = weights['token_embedding.weight'] # [49408,512]
        self.position = weights['positional_embedding']    # [77,512]
        self.blocks = []
        for layer in range(12):
            prefix = 'transformer.resblocks.' + str(layer)
            self.blocks.append(TransformerBlock(weights, prefix, 8))
        self.post_norm = LayerNorm(weights['ln_final.weight'], weights['ln_final.bias'])
        self.projection = weights['text_projection']       # [512,512]

    def embed(self, tokens):
        """Provided: Look up word vectors and add the learned positions."""
        # Step 1: Gather one 512-feature vector per token; [B,77,512].
        words = self.embedding[tokens]

        # Step 2: Add positions by broadcasting over the batch axis.
        return words + self.position

    def __call__(self, tokens):
        """TODO-07: Pool the EOT text token and return unit vectors; [B,512]."""
        # Step 1: Look up word vectors and add positions; [B,77,512]. (provided)
        x = self.embed(tokens)

        # Step 2: Run all 12 Transformer layers, hiding future tokens. [TODO-07]
        # This actual OpenCLIP tower uses causal attention without a padding mask.
        # causal=True makes position i attend only to keys 0..i, so trailing PAD
        # tokens can never leak information into the EOT token we pool later.
        for block in self.blocks:
            x = block(x, causal=True)

        # Step 3: Apply feature normalization to all output tokens; [B,77,512]. (provided)
        x = self.post_norm(x)

        # Step 4: Locate the first EOT=49407 token for each sample; [B]. [TODO-07]
        # EOT is the largest token ID; a basic loop also handles EOT inside user text.
        # (We want the first EOT because the real end-of-text is placed before padding.)
        eot_positions = []
        for index in range(tokens.shape[0]):
            row = tokens[index]
            position = len(row) - 1          # fallback: last position
            for column in range(len(row)):
                if int(row[column]) == 49407:
                    position = column
                    break
            eot_positions.append(position)

        # Step 5: Slice one EOT vector per sample, then stack; [B,512]. [TODO-07]
        # Take x[sample, eot_position, :] for every sample -> [B,512].
        pooled = np.stack([x[index, eot_positions[index]] for index in range(len(eot_positions))])

        # Step 6: Project pooled vectors into the shared space; [B,512]. [TODO-07]
        # text_projection is [in,out]; do NOT transpose it.
        output = pooled @ self.projection

        # Step 7: Sum squared features, then take sqrt for row lengths; [B,1]. (provided)
        squared = output * output
        lengths = np.sqrt(squared.sum(axis=-1, keepdims=True))

        # Step 8: Clamp lengths below 1e-12 with boolean indexing. (provided)
        lengths[lengths < 1e-12] = 1e-12

        # Step 9: Divide each vector by its length using broadcasting; [B,512]. (provided)
        return output / lengths
