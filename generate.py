import os
import argparse
import torch
import tiktoken

from model import GPT
from config import GPTConfig

def main():
    parser = argparse.ArgumentParser(description="Generate stories using trained storyGPT")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/storyGPT_best.pt", help="Path to model checkpoint .pt file")
    parser.add_argument("--prompt", type=str, default="Once upon a time, there was a little boy named Timmy who found a magic key.", help="Prompt to condition story generation")
    parser.add_argument("--max_new_tokens", type=int, default=250, help="Maximum number of tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature (lower = more deterministic, higher = more creative)")
    parser.add_argument("--top_k", type=int, default=100, help="Top-k sampling cutoff (optional, default 100)")
    parser.add_argument("--num_samples", type=int, default=1, help="Number of stories to generate")
    args = parser.parse_args()

    # Determine device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device for inference: {device}")

    # Load model checkpoint
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found at {args.checkpoint}. Please train the model first.")

    print(f"Loading checkpoint from: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    # Recreate the config and model structure
    gpt_config = checkpoint['gpt_config']
    print(f"Model config: {gpt_config}")
    
    model = GPT(gpt_config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    # Set up tokenizer
    enc = tiktoken.get_encoding("gpt2")
    
    # Encode the prompt
    print(f"\nPrompt: \"{args.prompt}\"")
    print("-" * 50)

    # Convert prompt to token IDs
    prompt_tokens = enc.encode_ordinary(args.prompt)
    context_tensor = torch.tensor(prompt_tokens, dtype=torch.long, device=device).unsqueeze(0)

    # Generate stories
    with torch.no_grad():
        for i in range(args.num_samples):
            if args.num_samples > 1:
                print(f"\n--- Story Sample {i+1} ---")
            
            # Generate token sequence
            # context_tensor is shape (1, T)
            generated_tensor = model.generate(
                context_tensor, 
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k
            )
            
            # Decode the tokens back to human-readable string
            generated_tokens = generated_tensor[0].tolist()
            story = enc.decode(generated_tokens)
            
            print(story)
            print("-" * 50)

if __name__ == "__main__":
    main()
