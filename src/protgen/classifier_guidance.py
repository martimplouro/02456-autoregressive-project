import torch
import torch.nn.functional as F

def guided_sample_protein(train_dataset, generative_model, predictive_model, target_family, lambda_guidance, max_length=127): # checkar o max length
    sampled_sequence = [1] # <BOS>
    valid_tokens = list(range(3, 23))

    for i in range(max_length):
        context = torch.tensor([sampled_sequence])

        with torch.no_grad():

            generative_logits = generative_model(context)[0, -1]
            log_prog_generative = F.log_softmax(generative_logits[valid_tokens], dim=0)

            
            candidate_sequences = []
            
            for token in valid_tokens:
                candidate_sequence = sampled_sequence + [token]
                candidate_sequences.append(candidate_sequence)
            
            candidates = torch.tensor(candidate_sequences)
            lengths = torch.full([20], len(candidate_sequence), dtype=torch.int64)

            predictor_logits = predictive_model(candidates, lengths)
            log_progs_predictor = F.log_softmax(predictor_logits, dim=1)[:, target_family] # selects only the prob of the family we want to generate

            guided_logits = log_prog_generative + lambda_guidance * log_progs_predictor
            next_token_idx = torch.distributions.Categorical(logits=guided_logits).sample().item() # gives us the index of the next token in the valid_token list
            next_token = valid_tokens[next_token_idx]

        sampled_sequence.append(next_token)

    return train_dataset.decode(torch.tensor(sampled_sequence[1:]))



