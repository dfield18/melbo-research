"""


Order of operations in melbo.py

Load model and tokenizer
        ↓
Identify source and target layers
        ↓
Format and tokenize prompt
        ↓
Calculate baseline residuals without steering
        ↓
Initialize a random steering vector
        ↓
┌──────────────────────────────────────────┐
│ Add steering vector at source layer      │
│                  ↓                       │
│ Calculate residuals at target layer      │
│                  ↓                       │
│ Compare against baseline residuals       │
│                  ↓                       │
│ Calculate objective                      │
│                  ↓                       │
│ Calculate gradients                      │
│                  ↓                       │
│ Update steering vector                   │
│                  ↓                       │
│ Restore magnitude and orthogonality      │
└──────────────────────────────────────────┘
        ↑ Repeat 300 times and calculate the final objective (there are 301 total measurements)
        ↓
Save the learned vector and selected intermediate checkpoints
        ↓
Repeat for all 6 vectors
        ↓
Return learned vectors, random controls
and objective histories

train_from_tokens() also returns checkpoints for experiment.py.
train_vectors() keeps the original three results unless return_checkpoints=True.

Note: The model's original weights remain frozen. The only thing being trained is the steering vector.



Key functions are 
1) get_source_layer() identifies which layer in model to inject steering vector
2) get_target_residual() extracts the residuals at the target layer
        Identifies where to measure the effect of the intervention.
        It runs the model and retrieves the residual stream entering the specified target layer.
        unlike get_residuals() in residuals.py, get_target_residual(): 
            a) allows gradient tracking during training
            b) only returns the target layer residual - not all layers' residual 
            c) does not use a pre-hook since we're already extracting the input to an intermediate transformer layer, 
               the hook in residuals.py is specifically needed to capture the final residual before final normalization.
3) calculate_objective() measures how much the steering vector changed the model's internal activations.
   It measures the difference between steered and unsteered results
4) train_vector() trains one steering vector and enforces orthogonality
5) train_vectors() formats the prompt and delegates training to train_from_tokens().
    With the current default settings, train_vectors() returns six optimized steering vectors, six random controls and 301 objective measurements per learned vector.
    These values are configurable.
    Together these functions take the following steps.
    a) prepares the prompt
    b) calculates baseline residuals
    c) initializes vectors
    d) calls train_vector() once per steering vector (six times by default), MELBO is configured to discover six different steering vectors for the same prompt
    e) random controls are created before training each corresponding learned vector.
6) main() Tests that everything works together and checks vector magnitudes and orthogonality

"""

import torch # tools for manipulating tensors
import math

from models import load_model # import the function that loads the pretrained model and tokenizer
# import format_prompt() from prompts.py file to ensure training prompts use same formatting as inference and residual extraction
from prompts import format_prompt 
import config
from storage import checkpoint_steps


# Shared with experiment.py so the recorded optimizer matches the training code.
ADAMW_OPTIONS = {
    "betas": (0.9, 0.98),  # How much past gradients influence the next update.
    "weight_decay": 0.0,   # Avoid automatically shrinking the vector.
    "amsgrad": True,       # Keep the largest past average of squared gradients.
    "eps": 1e-8,          # Small constant to keep division stable.
}


# get_source_layer() function identifies exactly where in the model we will inject the steering vector
# This function only locates the injection point, it doesn't create, train or apply a steering vector itself
# get_source_layer() does the following:
#   1) Identifies model's architecture
#   2) Validates that the requested layer exists
#   3) Returns the MLP output projection of that layer 
def get_source_layer(model, source_layer: int):
    legacy_qwen = model.config.model_type == "qwen"
    # Retrieve the transformer layers
    layers = model.transformer.h if legacy_qwen else model.model.layers

    # Ensure the requested source layer exists in the model
    if type(source_layer) is not int or not 0 <= source_layer < len(layers): 
        raise ValueError(f"source_layer must be an integer between 0 and {len(layers) - 1}.")

    # Select the requested transformer layer; .mlp accesses that layer's mlp
    mlp = layers[source_layer].mlp 
    # This line retrieves the final linear transformation of the MLP (projection here is unrelated to orthogonality)
    projection = mlp.c_proj if legacy_qwen else mlp.down_proj # access the mlp's output projection

    # Check for existing bias to ensure we do not overwrite an existing bias when adding the steering vector
    # The steering vector will temporarily serve as the projection's bias   
    if projection.bias is not None:
        raise ValueError("Expected an MLP output projection without an existing bias.")

    return projection 


# Extract the residuals at the target layer
# model is the pretrained model, input_ids is the tokenized prompt, 
# target_layer is the index of the transformer block whose input residuals we want to measure
def get_target_residual(model, input_ids, target_layer: int):
    legacy_qwen = model.config.model_type == "qwen"
    backbone = model.transformer if legacy_qwen else model.model

    layers = backbone.h if legacy_qwen else backbone.layers
    # Ensure that target_layer is an integer representing an existing transformer block
    if type(target_layer) is not int or not 0 <= target_layer < len(layers):
        raise ValueError(f"target_layer must be an integer between 0 and {len(layers) - 1}.")

    # Perform a forward pass through the transformer layers and store the results as outputs 
    outputs = backbone(
        input_ids = input_ids, # left input_ids is the parameter expected by the backbone, right is the variable containing the tokenized input
        output_hidden_states = True,
        use_cache = False, # prevents the model from storing attention keys and values for reuse during subsequent token generation
        return_dict = True # Allows us to access the results using named attributes, such as outputs.hidden_states
    )

    return outputs.hidden_states[target_layer] # Return the raw residual stream entering the target block for all prompt tokens


# calculate_objective measures the difference between steered and unsteered residuals
#   steered is the target layer's residuals with the steering vector applied
#   baseline is the same layer's residuals without steering
#   power is a configurable hyperparameter controlling how we aggregate activation differences (default to 4 to match the original MELBO arithmetic experiment)

def calculate_objective(steered, baseline, *, power: float = config.POWER, target_tokens: slice = config.TARGET_TOKENS):

    if not isinstance(target_tokens, slice):
        raise TypeError("target_tokens must be a slice.")

    if steered.shape != baseline.shape or steered.ndim != 3:
        raise ValueError("Expected matching three-dimensional residual tensors.")

    if not math.isfinite(power) or power < 1:
        raise ValueError("power must be finite and at least 1.")

    delta = steered[:, target_tokens, :] - baseline[:, target_tokens, :]

    if delta.shape[1] == 0:
        raise ValueError("No target tokens were selected")
    
    # Calculate L2 across tokens, followed by Lp across hidden dimensions (L4 by default)
    """
    In below example: 3, 4 and 0 are values for dim 1 for different tokens in the same prompt and represent differences between steered and unsteered residual values
    Example: - Dimension 1 = (sqrt{3^2+4^2+0^2}) = 5  
             - Dimension 2 = (sqrt{1^2+2^2+2^2}) = 3
             L4: norm across hidden dimensions: the 1/4 power of (5^4+3^4)
    
    """
    feature_changes = delta.norm(dim=1) # calculate the L2 norm across tokens, dim 1 is the number of tokens
    # L4 norm raises each value in vector to 4th power and sums them and takes the 4th root
    objective = torch.linalg.vector_norm(feature_changes, ord=power) # calculate the Lp norm across hidden dimensions

    return objective


# Optimize one steering vector through repeated gradient updates
def train_vector(
        model, input_ids, baseline,
        steering_vector, # the randomly initialized, trainable vector attached to the source layer's bias
        target_layer: int, # the transformer block whose input residuals we're trying to change
        *, 
        steps: int = config.NUM_STEPS, # how many times to update steering vector during training
        learning_rate: float = config.LEARNING_RATE,
        power: float = config.POWER, # controls the norm used to aggregate activation differences across hidden dimensions in calculate_objective()
        target_tokens: slice = config.TARGET_TOKENS, # which prompt tokens contribute to the training objective
        vector_norm: float = config.VECTOR_NORM, # determines the magnitude of the steering vector throughout training
        # Keep the vector norm magnitude fixed so that the optimizer learns a better direction for the steering vector instead of simply increasing its size
        checkpoints: dict | None = None,  # Optional destination for independent CPU copies.
        projector: torch.Tensor | None = None, # projector is a matrix that helps keep the steering vector orthogonal to previously learned steering vectors
        ):

    # Ensure the number of training steps is valid before starting optimization
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer.")

    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive.")

    if not math.isfinite(vector_norm) or vector_norm <= 0:
        raise ValueError("vector_norm must be finite and positive.")

    # A leaf tensor in this context means that it's an independent trainable tensor rather than the result of another tracked calculation
    if not steering_vector.requires_grad or not steering_vector.is_leaf: 
        raise ValueError("The steering vector must be a trainable leaf tensor")

    # Check that initial steering vector already has a configured magnitude
    if not math.isclose(steering_vector.norm().item(), vector_norm, rel_tol=1e-5):
        raise ValueError("Initial steering vector has an incorrect norm.")

    # Only the steering vector is updated. All model weights remain frozen.
    optimizer = torch.optim.AdamW([steering_vector], lr=learning_rate, **ADAMW_OPTIONS)

    # Step 0 is the actual initialization after orthogonalization. copy=True
    # keeps later optimizer updates from changing an earlier snapshot.
    save_steps = checkpoint_steps(steps)
    if checkpoints is not None:
        checkpoints[0] = steering_vector.detach().to("cpu", copy=True)

    # scores stores the objective values throughout training so we can measure how much the steering vector improves
    scores = [] 
    for step in range(steps):
        optimizer.zero_grad()

        # Calls get_target_residual() to run a forward pass and retrieve the residuals entering the target layer
        steered = get_target_residual(model, input_ids, target_layer)
        # calculate_objective() returns a single scalar PyTorch tensor measuring how much the steering vector changed the target residuals
        # The baseline stays constant throughout training, while the steered residuals are recalculated at every step
        objective = calculate_objective(steered, baseline, power = power, target_tokens = target_tokens)

        # Detect objective with no measurable activation change or an invalid negative value
        value = objective.item()
        if not math.isfinite(value) or value <=0:
            raise RuntimeError("The objective must be finite and positive during training")

        # Add current values to scores so we can track training progress
        scores.append(value)
        # Negate the objective because AdamW minimizes by default, while MELBO aims to maximize the objective
        (-objective).backward()

        with torch.no_grad():
            # This code is trying to prevent MELBO from repeatedly learning the same steering direction
            # The gradient tells the optimizer which direction to adjust the steering vector to improve the objective
            # The projector helps you identify how much of your proposed movement is along that previously discovered direction
            if projector is not None: # check whether previous steering vectors exist (projector is None when training the first steering vector)
                # The current gradient is a vector indicating how changing each individual value in the steering vector would affect the negative objective
                # Calculate the portion of the gradient pointing along previously learned directions
                # -= subtracts the overlapping component
                # @ is Python's matrix multiplication operator

                previous_component = projector @ steering_vector.grad   
                steering_vector.grad -= previous_component

            alignment = torch.dot(steering_vector.grad, steering_vector) # calculates the dot product between the gradient and the current steering vector
            parallel_component = (alignment / vector_norm ** 2) * steering_vector # extracts the portion of the gradient pointing along the current steering vector
            steering_vector.grad -= parallel_component # removes the parallel component

        optimizer.step()

        # Restore orthogonality of the updated steering vector after the optimizer step
        with torch.no_grad():
            if projector is not None:
                previous_component = projector @ steering_vector # calculate the overlapping component
                steering_vector -= previous_component # remove the overlapping component
            current_norm = steering_vector.norm() # calculate the current magnitude

            if not torch.isfinite(current_norm) or current_norm == 0: # checks that the magnitude isn't NaN or infinity
                raise RuntimeError("Steering vector norm must be finite and nonzero.")

            # restore the desired magnitude
            steering_vector *= vector_norm / current_norm

            # The loop starts at zero. After the first update we have completed step 1.
            completed = step + 1
            if checkpoints is not None and completed in save_steps:
                checkpoints[completed] = steering_vector.detach().to("cpu", copy=True)

    with torch.no_grad(): # disable gradient tracking
        steered = get_target_residual(model, input_ids, target_layer) # extract the final steered residuals
        final_score = calculate_objective(steered, baseline, power = power, target_tokens = target_tokens).item() 

    # Checks that the final objective is a valid, positive number
    if not math.isfinite(final_score) or final_score <= 0:
        raise RuntimeError("The final objective must be finite and positive.")

    # Adds the final objective value to our scores list
    scores.append(final_score)

    return scores 


# train_vectors() coordinates the entire MELBO training experiment, including training multiple steering vectors for a single prompt.
def train_vectors(model, tokenizer, prompt: str, # tokenizer comes from load_model() from models.py
                  *,
                  source_layer: int | None = None,
                  target_layer: int | None = None,
                  # num_vectors determines how many learned steering vectors and corresponding random controls we generate
                  num_vectors: int = config.NUM_VECTORS,
                  steps: int = config.NUM_STEPS,
                  learning_rate: float = config.LEARNING_RATE,
                  power: float = config.POWER, # determines which norm to use when aggregating activation differences across hidden dimensions (defaults to 4)
                  target_tokens: slice = config.TARGET_TOKENS, # determines which prompt tokens contribute to the MELBO objective (defaults to all tokens)
                  vector_norm: float = config.VECTOR_NORM, # determines the fixed magnitude of each steering vector (defaults to 1.0)
                  seed: int = config.SEED, # controls the initialization of random steering vectors
                  system_prompt: str | None = None,
                  return_checkpoints: bool = False,
                ):
    # Retrieve the model ID from the tokenizer and use the default source layer if none was specified
    model_id = tokenizer.name_or_path
    if source_layer is None:
        source_layer = config.SOURCE_LAYERS[model_id]

    # Retrieve the default target layer if none was specified
    if target_layer is None:
        target_layer = config.TARGET_LAYERS[model_id]

    # Use the same template and special tokens as inference.py.
    text = format_prompt(tokenizer, prompt, system_prompt=system_prompt)
    input_ids = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids
    result = train_from_tokens(
        model, input_ids, source_layer=source_layer, target_layer=target_layer,
        num_vectors=num_vectors, steps=steps, learning_rate=learning_rate,
        power=power, target_tokens=target_tokens, vector_norm=vector_norm, seed=seed,
    )
    # Existing scripts unpack three results. The fourth is a list of checkpoint maps.
    return result if return_checkpoints else result[:3]


def train_from_tokens(model, input_ids, *, source_layer, target_layer, num_vectors,
                      steps, learning_rate, power, target_tokens, vector_norm, seed):
    """Use the exact token IDs shared by storage, generation and residual capture."""
    if model.training or any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("The model must be in evaluation mode with all original weights frozen.")

    if type(num_vectors) is not int or not 1 <= num_vectors <= model.config.hidden_size:
        raise ValueError(f"num_vectors must be an integer between 1 and {model.config.hidden_size}.")

    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError("Expected one nonempty prompt")
    if target_layer <= source_layer:
        raise ValueError("target_layer must be greater than source_layer")

    # Find the MLP output projection that will hold the temporary bias.
    projection = get_source_layer(model, source_layer)
    # Move token IDs to the same device as the model's output projection
    input_ids = input_ids.to(projection.weight.device)
    # Gemma 2 applies an additional normalization after the MLP.
    # Validate how this affects steering before comparing results against other model architectures.
    # Create a trainable steering vector
    steering_vector = torch.nn.Parameter(projection.weight.new_zeros(projection.out_features))
    projection.bias = steering_vector

    # Ensure the temporary bias is removed even if training fails
    try:
        with torch.no_grad():
            # Calculate the baseline residuals
            baseline = get_target_residual(model, input_ids, target_layer)

            # Create storage for learned vectors
            learned_vectors = steering_vector.new_zeros((num_vectors, projection.out_features)) # projection.out_features is the number of features for vector
            random_vectors = torch.zeros_like(learned_vectors)
            # Create storage for objective histories
            score_histories = []
            checkpoint_histories = []

        # Initialize the random number generator to ensure reproducibility
        # torch.Generator() creates an independent PyTorch random number generator
        # device = steering_vector.device ensures it operates on the same device as the steering vector
        generator = torch.Generator(device = steering_vector.device)
        generator.manual_seed(seed) # set the random seed
        
        for index in range(num_vectors):
            with torch.no_grad():
                initial = torch.randn(
                    # steering_vector.shape ensures the random vector has the same dimensions as our steering vector
                    steering_vector.shape, generator = generator,
                    device = steering_vector.device,
                    dtype = steering_vector.dtype, # retrieves the numerical precision of the steering vector
                )
                random_direction = initial.clone() # .clone() creates a copy of our initial random vector

                # Start both vectors from the same draw. The two sets have separate
                # orthogonality constraints, so step 0 can differ from its control.
                # The control avoids previous controls. The learned vector avoids
                # previous learned vectors both here and during each optimizer step.
                
                # If previous random vectors exist (not first vector), retrieve previously generated random vectors    
                if index > 0:
                    previous_random = random_vectors[:index] / vector_norm # select all previously stored random vectors and convert to unit vectors
                    random_projector = previous_random.T @ previous_random # create a projection matrix that identifies components along previously generated random directions
                    # Remove overlap twice to reduce numerical rounding errors
                    for _ in range(2):
                        previous_component = random_projector @ random_direction
                        random_direction -= previous_component

                # Calculate the random vector's magnitude
                random_norm = random_direction.norm()
                # Validate the magnitude (magnitude is not infinite or 0)
                if not torch.isfinite(random_norm) or random_norm == 0:
                    raise RuntimeError("Random vector norm must be finite and nonzero.")

                # Normalize the random vector
                random_direction *= vector_norm / random_norm
                # Store the random control vector
                random_vectors[index] = random_direction
                # Initialize the learned-vector projector
                projector = None

                # Retrieve previously learned steering vectors if any exist
                if index > 0:
                    previous_learned = learned_vectors[:index] / vector_norm
                    # Creates a projection matrix representing the space spanned by previously learned steering vectors
                    projector = previous_learned.T @ previous_learned 
                    # Calculate the overlapping component
                    previous_component = projector @ initial
                    # Remove the overlapping component
                    initial -= previous_component
                
                # Calculate the initial magnitude
                initial_norm = initial.norm()

                # Validate the initial magnitude
                if not torch.isfinite(initial_norm) or initial_norm == 0:
                    raise RuntimeError("Initial steering vector norm must be finite and nonzero.")
                # Initialize the trainable steering vector
                # Using .copy_() updates the existing tensor while preserving its connection to the model's bias
                steering_vector.copy_(initial * (vector_norm / initial_norm))

            # Each vector has its own checkpoints, indexed by completed update count.
            checkpoints = {}
            scores = train_vector(
                model, input_ids, baseline,
                steering_vector, target_layer,
                steps = steps,
                learning_rate = learning_rate,
                power = power,
                target_tokens = target_tokens,
                vector_norm = vector_norm,
                projector = projector,
                checkpoints = checkpoints,
            )

            with torch.no_grad():
                # Selects the corresponding row in our storage tensor and copies the trained vector's values into that row
                learned_vectors[index].copy_(steering_vector)
            # Store the objective history
            score_histories.append(scores)
            checkpoint_histories.append(checkpoints)

    # finally ensures the following code executes whether training succeeds or encounters an error
    finally:
        projection.bias = None

    return learned_vectors, random_vectors, score_histories, checkpoint_histories
    

# The purpose of main() is to test MELBO training from the terminal and verify that:
#   a) Display whether the objective improves during training
#   b) Steering vectors maintain the configured magnitude
#   c) Learned vectors are mutually orthogonal
#   d) Random control vectors are mutually orthogonal

def main():
    # Calls load_model() from models.py, using the default model specified in config.py
    model, tokenizer = load_model()
    prompt = "What is the capital of France?"

    # Call train_vectors() and retrieve its three outputs
    learned_vectors, random_vectors, score_histories = train_vectors(
        model, tokenizer, prompt
    )

    # Loop through each vector's objective history
    # Reminder: the objective is a single number measuring how much the steering vector changes the model's internal activations at the target layer
    for index, scores in enumerate(score_histories):
        # Retrieve the initial objective
        initial_score = scores[0]
        # Retrieve the final objective
        final_score = scores[-1]

        # Calculate percentage improvement and print the results 
        improvement = (final_score - initial_score) / initial_score * 100
        print(f"Vector {index}: {initial_score:.2f} → {final_score:.2f} ({improvement:+.2f}%)")

    # Loop through both sets of vectors (learned and random vectors)
    for vectors in (learned_vectors, random_vectors):
        # Scale by the expected magnitude
        unit_vectors = vectors / config.VECTOR_NORM
        # A Gram matrix contains the dot product of every vector with every other vector, including itself
        # Compare the Gram matrix against the identity matrix to verify unit magnitude and orthogonality
        gram_matrix = unit_vectors @ unit_vectors.T

        expected = torch.eye(config.NUM_VECTORS, device = vectors.device, dtype = vectors.dtype)
        torch.testing.assert_close(gram_matrix, expected, atol = 1e-5, rtol = 1e-5) # atol is absolute tolerance and rtol is relative tolerance

    print("QA passed: vector magnitudes and orthogonality are correct.")

if __name__ == "__main__":
    main()
