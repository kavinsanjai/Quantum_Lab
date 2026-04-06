# Quantum Reinforcement Learning for Lunar Lander

This project demonstrates a hybrid quantum-classical reinforcement learning agent that learns to land a lunar lander. The policy network, which decides the actions, is a Parameterized Quantum Circuit (PQC) implemented using PennyLane.

## How It Works: A Hybrid Quantum-Classical Approach

This project is a "hybrid" system, meaning it uses both classical and quantum computing components that work together.

### Where is the Quantum?

The "brain" of the agent is a quantum circuit. Here’s how it's used:

1.  **State Encoding (`state_encoding_layer`):** The classical state of the Lunar Lander (its position, velocity, angle, etc.) is taken from the simulation and "encoded" into the quantum circuit. We use angle encoding, where each state variable is mapped to a rotation angle of a qubit gate (`qml.RY`). This transforms classical data into a quantum state.

2.  **Policy Network (`quantum_circuit_fixed`):** The main quantum circuit acts as the policy network. It's a `qml.qnode` that:
    *   Takes the encoded state as input.
    *   Applies several layers of trainable quantum gates (`variational_layer`). These layers include rotations and entangling `CNOT` gates, allowing the circuit to learn complex relationships in the data.
    *   This is a **Variational Quantum Circuit**, where the parameters of the gates are the "weights" that get trained.

3.  **Action Selection (`QuantumPolicyAgent.forward`):**
    *   The circuit is executed, and we measure the expectation values of Pauli-Z operators on pairs of qubits.
    *   The results of these quantum measurements are four classical numbers.
    *   These numbers are then passed through a classical `softmax` function to create a probability distribution over the four possible actions (do nothing, fire left, main, or right engine).

4.  **Gradient Calculation (`diff_method='parameter-shift'`):** To train the quantum circuit, we need to calculate gradients. Since we can't use traditional backpropagation on a real quantum circuit, PennyLane uses the **parameter-shift rule**. This is a quantum-native way to compute gradients by running the circuit with slightly shifted parameters.

### The Classical Wrapper

The quantum circuit is managed by a classical framework:

*   **Environment (`gymnasium`):** The `LunarLander-v2` environment is purely classical. It provides the state, executes the agent's actions, and calculates the reward.
*   **Training Loop (REINFORCE):** The main training loop is classical. It:
    *   Collects experience from the environment by running episodes.
    *   Calculates the policy loss based on the rewards.
    *   Uses the **PyTorch `Adam` optimizer** to update the parameters of the quantum circuit based on the gradients computed by the parameter-shift rule.
*   **Agent Class (`QuantumPolicyAgent`):** This class is a classical wrapper that holds the quantum circuit's parameters and orchestrates the interaction between the quantum policy and the classical training loop.

---

## Notebook Cell Explanations

### Cell 1: Title
A markdown cell with the title of the notebook.

### Cell 2: Imports and Device Setup
- **Imports**: Loads all necessary libraries:
    - `pennylane` for quantum machine learning.
    - `torch` for tensor operations and optimization.
    - `gymnasium` for the reinforcement learning environment.
    - `matplotlib`, `imageio`, `io` for visualization and creating animations.
- **Device Setup**: Configures the PennyLane quantum device. We use `default.qubit`, which is a simulator, and set `wires=8` for our 8-qubit circuit.

### Cell 3: Project Overview
A markdown cell providing a high-level overview of the project.

### Cell 4: Section Header
A markdown header for the library setup section.

### Cell 5: Quantum Circuit Helper Functions
- `state_encoding_layer(state, num_qubits)`: Encodes the 8-dimensional classical state vector into the quantum circuit using angle encoding (`RY` gates).
- `variational_layer(params, layer_idx, num_qubits)`: Defines a single trainable layer of the quantum circuit, consisting of trainable rotations (`RY` gates) and entangling `CNOT` gates.

### Cell 6: Quantum Circuit Architecture
A markdown cell describing the architecture of the quantum circuit.

### Cell 7: Main Quantum Circuit (`quantum_circuit_fixed`)
- This is the core of the quantum policy network, defined as a PennyLane `qml.qnode`.
- It uses a data re-uploading pattern, where the state is encoded multiple times between variational layers to increase the circuit's expressiveness.
- It returns 4 expectation values from measuring pairs of qubits, which will be mapped to the 4 actions of the lander.

### Cell 8: PQC Structure
A markdown cell explaining the structure of the Parameterized Quantum Circuit.

### Cell 9: Environment Setup
- Initializes the `LunarLander-v2` environment from the `gymnasium` library.
- Sets `render_mode="rgb_array"` which is crucial for capturing frames to create the animations.

### Cell 10: Quantum Policy Agent Class
- `class QuantumPolicyAgent`: A Python class that wraps the quantum circuit.
- `__init__`: Initializes the agent, creates the trainable parameters (`self.params`) for the quantum circuit as a `torch.Tensor`, and sets up the `Adam` optimizer.
- `forward`: Executes the quantum circuit and converts its output into action probabilities using a softmax function.
- `select_action`: Samples an action from the probability distribution generated by the `forward` method.
- `get_policy_loss`: Calculates the policy gradient loss (REINFORCE algorithm).
- `update_parameters`: Performs the optimization step. It calls `loss.backward()`, which triggers PennyLane to use the parameter-shift rule to compute gradients for the quantum parameters, and then `optimizer.step()` to update them.

### Cell 11: Environment Details
A markdown cell describing the LunarLander environment's state space, action space, and reward structure.

### Cell 12: Episode and Animation Collector (`collect_episode_frames`)
- This function runs a single episode in the environment using the agent's policy.
- It collects the state, action, and reward at each step.
- Crucially, it calls `env.render()` at each step to capture image frames for the animation, which it returns.

### Cell 13 & 14: Training Algorithm and Gradient Method
Markdown cells explaining the REINFORCE algorithm and the Parameter-Shift rule for quantum gradients.

### Cell 15: Main Training Loop
- This is the main execution cell.
- It initializes the `QuantumPolicyAgent`.
- It loops for `num_episodes`:
    1.  Calls `collect_episode_frames` to run an episode and get the trajectory and animation frames.
    2.  Calculates the discounted returns and advantages (classical RL steps).
    3.  Computes the loss and updates the agent's quantum parameters for each step in the trajectory.
    4.  Prints the results for the epoch.
    5.  **Creates an animation in memory** from the collected frames and displays it directly in the notebook output.

### Cell 16 onwards: Visualization
- These cells use `matplotlib` to create various plots to analyze the training results, such as:
    - Reward per episode.
    - Episode length per episode.
    - Training loss over time.
    - Detailed analysis of the best, worst, and random episodes.
    - An interactive widget to explore the details of any given episode.

