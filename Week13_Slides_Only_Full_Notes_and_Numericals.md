# WEEK 13 --- NLP: Encoder--Decoder, Attention and Transformers

**Slide-only study notes, ASCII diagrams, formula sheet, numerical
problem types, worked examples and practice bank**

**Source:** *NLP Unit 3, Week 13* lecture slides, Dr. Jigar Shah, 17
pages, dated 26-10-2026.

> **Scope rule:** This document follows the uploaded slides. It
> preserves the slide terminology and formulas. Where the slides explain
> a topic conceptually but do not give a numerical equation, that
> limitation is stated rather than filling the gap with an unrelated
> formula.

------------------------------------------------------------------------

# Contents

1.  Encoder--Decoder Architecture
2.  LSTM Encoder--Decoder Architecture
3.  Limitations of the Basic Encoder--Decoder
4.  Attention Mechanism
5.  Attention in LSTM: Numerical Calculation
6.  Foundation of Transformer Architecture
7.  Basic Transformer Architecture
8.  Self-Attention and Multi-Head Attention
9.  Positional Encoding, FFN, Add & Norm
10. Three Places Where Transformers Apply Attention
11. Major LLM Models, Applications and Limitations
12. Conclusion and Way Forward
13. Complete Formula Sheet
14. All Numerical Problem Types Supported by the Slides
15. Worked Numerical Examples
16. Practice Question Bank
17. Answer Key
18. What the Slides Do Not Specify Numerically

------------------------------------------------------------------------

# 1. Encoder--Decoder Architecture

## 1.1 Neural Machine Translation

Neural Machine Translation (NMT) translates a sentence (X) from a source
language into a sentence (Y) in a target language.

\[ X = (x_1,x_2,`\ldots`{=tex},x_n)
`\quad`{=tex}`\longrightarrow`{=tex}`\quad`{=tex} Y =
(y_1,y_2,`\ldots`{=tex},y_m) \]

The input and output sequence lengths need not be equal:

\[ T_x `\ne `{=tex}T_y \]

Examples of sequence-to-sequence tasks shown in the slides:

-   **Summarization:** long text (`\rightarrow`{=tex}) short text.
-   **Dialogue:** previous utterances (`\rightarrow`{=tex}) next
    utterance.
-   **Machine translation:** source-language sentence
    (`\rightarrow`{=tex}) target-language sentence.

The slides state that standard synchronous RNNs can fail when input and
output sequence lengths differ. Sutskever et al. (2014) and Cho et
al. (2014) introduced the Seq2Seq encoder--decoder framework.

## 1.2 Main components

1.  **Encoder:** accepts the input sequence (x_1,`\ldots`{=tex},x_n) and
    generates contextualized representations
    (h_1^e,`\ldots`{=tex},h_n^e).
2.  **Context vector:** (c), a function of the encoder representations,
    conveys the essence of the input to the decoder.
3.  **Decoder:** accepts (c) and generates a target sequence of hidden
    states and output tokens. The output can have an arbitrary length.

### ASCII diagram: basic encoder--decoder

``` text
 Source sequence                         Target sequence
 x1       x2       ...       xn          y1       y2       ...       ym
 |        |                  |           ^        ^                  ^
 v        v                  v           |        |                  |
+-------------------------------+       +-------------------------------+
|            ENCODER            | ----> |            DECODER            |
+-------------------------------+   c   +-------------------------------+
       input representations                 generated outputs

        X = (x1,...,xn)                       Y = (y1,...,ym)
```

### Flow

``` text
Input tokens
    |
    v
+---------+
| Encoder |
+---------+
    |
    v
Context vector c
    |
    v
+---------+
| Decoder |
+---------+
    |
    v
Output tokens
```

**Slide reference:** pages 1--2.

------------------------------------------------------------------------

# 2. LSTM Encoder--Decoder Architecture

The slides illustrate an LSTM encoder and an LSTM decoder.

-   At each encoder time step, the LSTM maintains a hidden state (h_t)
    and a cell state (c_t).
-   The final encoder state summarizes the input sequence and is used as
    the context passed to the decoder.
-   The decoder is initialized using the final encoder state.
-   The decoder generates the output sequence word by word.
-   START and END tokens are added to the output sequence.
-   The example diagram shows an English input sequence and a Hindi
    output sequence.

### ASCII diagram: LSTM encoder

``` text
       x1             x2             x3
       |              |              |
       v              v              v
   +--------+     +--------+     +--------+
h0,c0 ---> | LSTM  | --> | LSTM  | --> | LSTM  | ---> final state
           +--------+     +--------+     +--------+
              |              |              |
           h1,c1          h2,c2          h3,c3

              ENCODER: reads the input sequence
```

### ASCII diagram: LSTM decoder

``` text
        Context / final encoder state
                    |
                    v
             +-------------+
START ------>| Decoder LSTM|----> y1
             +-------------+
                    |
                    v
             +-------------+
 previous -->| Decoder LSTM|----> y2
 output      +-------------+
                    |
                   ...
                    |
                    v
                  END
```

### Combined architecture

``` text
 INPUT SEQUENCE                              OUTPUT SEQUENCE

 x1       x2       x3                       START      y1       y2      END
 |        |        |                          |        ^        ^        ^
 v        v        v                          v        |        |        |
+----+  +----+  +----+       context       +----+   +----+   +----+
|LSTM|->|LSTM|->|LSTM|-------------------->|LSTM|-->|LSTM|-->|LSTM|
+----+  +----+  +----+                     +----+   +----+   +----+
  Encoder                                     Decoder
```

**Important distinction:** the slides show the LSTM states and the
architecture diagram, but do not provide numerical LSTM gate equations
or gate parameters.

**Slide reference:** page 3.

------------------------------------------------------------------------

# 3. Limitations of the Basic Encoder--Decoder

The basic encoder--decoder compresses the entire input sequence into one
context vector (c).

\[ (x_1,x_2,`\ldots`{=tex},x_n)`\longrightarrow `{=tex}c \]

This can cause information loss because all input information must fit
into one fixed-length vector. The decoder then has to decipher the input
information from that single vector.

## Solution: Attention mechanism

Bahdanau et al. (2015) introduced the attention mechanism. It allows the
decoder to dynamically query and weight the intermediate encoder states
at every decoding step.

### ASCII diagram: bottleneck versus attention

``` text
BASIC ENCODER–DECODER

x1   x2   x3   ...   xn
 \    |    |         /
  \   |    |        /
   +----------------+
   |    Encoder     |
   +----------------+
          |
          v
     One context c
          |
          v
       Decoder


ENCODER–DECODER WITH ATTENTION

x1      x2      x3      ...      xn
 |       |       |                |
 v       v       v                v
h1      h2      h3      ...      hn
 \       |       |               /
  \      |       |              /
   \----- attention weighting -/
                 |
                 v
          Dynamic context ci
                 |
                 v
              Decoder
```

**Slide reference:** page 4.

------------------------------------------------------------------------

# 4. Attention Mechanism

Attention-based architecture attends to every encoder hidden state at
every decoder time step. It decides which source parts are more
important before making a prediction.

Each decoder hidden state receives a different, dynamic context vector.
The context vector is a function of all encoder states.

\[ c_i = `\text{context used at decoder step }`{=tex} i \]

The slides emphasize:

-   Attention lets the decoder focus on relevant parts of the source.
-   The context vector is generated again at each decoding step.
-   Attention improves NMT performance.
-   Attention provides interpretability: inspecting attention weights
    indicates what the decoder focused on.
-   Alignment can be obtained without explicitly training a separate
    alignment system.

### ASCII diagram: attention at decoder step (i)

``` text
ENCODER STATES
     h1          h2          h3          ...          hn
     |           |           |                        |
     +-----------+-----------+------------------------+
                 | attention scores / weights
                 v
          +-------------------+
          |  Attention layer  |
          +-------------------+
                 |
                 v
          Context vector ci
                 |
                 v
          +-------------------+
          | Decoder state i   |
          +-------------------+
                 |
                 v
            Output yi
```

**Slide reference:** pages 5 and 7.

------------------------------------------------------------------------

# 5. Attention Mechanism in LSTM: Numerical Calculation

The slide asks: **How are attention weights found to generate the
context vector for decoder step (i)?**

The steps shown are:

1.  Compute how relevant each encoder state is to the previous decoder
    state.
2.  Give each encoder state a score.
3.  Normalize scores using softmax.
4.  Use the weights to calculate a fixed-length context vector.

## 5.1 Dot-product attention score

The slide gives:

\[ `\operatorname{score}`{=tex}(h^d\_{i-1},h^e_j) =
h^d\_{i-1}`\cdot `{=tex}h^e_j \]

Where:

-   (h\^d\_{i-1}) = previous decoder hidden state.
-   (h\^e_j) = encoder hidden state at position (j).
-   The dot product measures the compatibility used for attention
    scoring.

## 5.2 Softmax attention weights

\[ `\alpha`{=tex}\_{ij} = `\operatorname{softmax}`{=tex} `\left`{=tex}(
`\operatorname{score}`{=tex}(h^d\_{i-1},h^e_j) `\right`{=tex}) \]

For scores (s_1,`\ldots`{=tex},s_n), softmax is:

\[ `\alpha`{=tex}\_j = `\frac{e^{s_j}}{\sum_{k=1}^{n}e^{s_k}}`{=tex} \]

The weights are non-negative and sum to one:

\[ `\sum`{=tex}\_{j=1}\^{n}`\alpha`{=tex}\_j=1 \]

## 5.3 Context vector

\[ c_i=`\sum`{=tex}*j`\alpha`{=tex}*{ij}h\^e_j \]

This is a weighted sum of encoder hidden states.

### ASCII calculation flow

``` text
Decoder state h(d)                 Encoder states h(e)
       |                         h1      h2      h3 ... hn
       |                          |       |       |      |
       +--------------------------+-------+-------+------+
                                  |
                                  v
                       Dot-product scores
                         [s1,s2,...,sn]
                                  |
                                  v
                               Softmax
                                  |
                                  v
                    Attention weights [a1,...,an]
                                  |
                                  v
                   Weighted sum of encoder states
                                  |
                                  v
                         Context vector ci
```

**Slide reference:** page 6.

------------------------------------------------------------------------

# 6. Foundation of Transformer Architecture

The slides describe the Transformer architecture as a foundation of
modern LLMs and a shift away from the sequential bottleneck of recurrent
models.

## 6.1 Problems with recurrent models

The slides identify three issues:

### A. Zero parallelization

A recurrent model has a strict temporal chain: step (t) requires the
output of step (t-1).

\[ h_t=`\tanh`{=tex}(W_hh\_{t-1}+W_xx_t) \]

There is no cross-token parallelism during the forward and backward
passes.

### B. Information loss

Long sequences can be compressed into one lossy fixed vector. The slide
notes that gradients can vanish or explode over long horizons, with
(T\>100) given as an example even with LSTM/GRU gating.

### C. Hardware idle

Recurrent state dependencies stall parallel GPU Tensor Cores. The slides
describe modern GPU Tensor Cores as optimized for dense, simultaneous
GEMM (General Matrix Multiply) operations.

### ASCII diagram: sequential recurrence

``` text
x1          x2          x3          x4
|           |           |           |
v           v           v           v
+------+    +------+    +------+    +------+
| RNN  |--->| RNN  |--->| RNN  |--->| RNN  |
+------+    +------+    +------+    +------+
   h1          h2          h3          h4

Each time step depends on the previous time step.
The sequence is processed in a temporal chain.
```

## 6.2 Paradigm shift

The slides identify the 2017 paper **"Attention Is All You Need"**
(Google Brain and Google Research).

Core thesis in the slides:

-   Strip away recurrence and convolutions entirely.
-   Rely exclusively on attention mechanisms to model global
    dependencies.
-   Allow tokens in a sequence to have a direct communication path.
-   Compute the sequence in parallel.

## 6.3 Complexity comparison

Let:

-   \(N\) = sequence length / number of tokens.
-   \(d\) = word embedding dimension.

  -------------------------------------------------------------------------------------------------------------
  Metric                                   Recurrent Models (LSTM)                 Transformer (Self-Attention)
  ------------------- -------------------------------------------- --------------------------------------------
  Time complexity per   (`\mathcal{O}`{=tex}(N`\cdot `{=tex}d\^2))   (`\mathcal{O}`{=tex}(N\^2`\cdot `{=tex}d))
  layer                                                            

  Sequential                  (`\mathcal{O}`{=tex}(N)), serialized     (`\mathcal{O}`{=tex}(1)), fully parallel
  operations                                                       

  Maximum path length                     (`\mathcal{O}`{=tex}(N))                     (`\mathcal{O}`{=tex}(1))
  between tokens                                                   
  -------------------------------------------------------------------------------------------------------------

### ASCII comparison

``` text
RECURRENT / LSTM                    TRANSFORMER SELF-ATTENTION

Token 1 -> Token 2 -> Token 3       Token 1 <----> Token 2
   |          |          |              ^  \       /  ^
 sequential dependencies               |   \     /   |
                                        v    \   /    v
                                    Token 3 <----> Token 4

LSTM: sequential operations O(N)       Transformer: parallel operations O(1)
LSTM path length O(N)                  Transformer path length O(1)
```

**Slide references:** pages 8--9.

------------------------------------------------------------------------

# 7. Basic Transformer Architecture

The canonical Transformer in the slides is attributed to Vaswani et
al. (2017).

## 7.1 Main architecture parts

### Encoder stack

-   Produces a bidirectional representation of the full contextual input
    sequence.

### Decoder stack

-   Uses causal self-attention.
-   Uses cross-attention over encoded states.

### Residual flow

-   The slide mentions Pre-LN (Pre-Layer Normalization) and residual
    additions as preserving uninterrupted gradient paths.

## 7.2 Three core architectural variants

  ------------------------------------------------------------------------
  Variant            Mechanism         Examples in       Domain in slides
                                       slides            
  ------------------ ----------------- ----------------- -----------------
  Encoder-only       Full              BERT, RoBERTa     Classification,
                     bidirectional                       text embeddings
                     attention                           

  Decoder-only       Causal masked     GPT-4, Llama,     Autoregressive
                     self-attention    Mistral           text generation

  Encoder--decoder   Bidirectional     T5, BART          Machine
                     cross-attention                     translation,
                                                         summarization
  ------------------------------------------------------------------------

### ASCII diagram: canonical Transformer

``` text
                         OUTPUT PROBABILITIES
                                  ^
                                  |
                               Softmax
                                  ^
                                Linear
                                  ^
                            +-----------+
                            | Decoder   |
                            | stack     |
                            +-----------+
                              ^       ^
                              |       |
                     causal self-   cross-attention
                      attention       from encoder
                              |       |
                              |       |
INPUT TOKENS                  |       |
     |                        |       |
     v                        |       |
+-------------+               |       |
| Embedding + |               |       |
| Positional  |               |       |
| Encoding    |               |       |
+-------------+               |       |
     |                        |       |
     v                        |       |
+-------------+               |       |
| Encoder     |---------------+-------+
| stack       |
+-------------+
     |
     v
Encoded representations
```

### ASCII diagram: encoder and decoder layer anatomy

``` text
ENCODER LAYER                     DECODER LAYER

Input                             Previous output tokens
  |                                         |
  v                                         v
Self-attention                       Masked self-attention
  |                                         |
Add & Norm                             Add & Norm
  |                                         |
Feed-forward network                  Encoder–decoder attention
  |                                         |
Add & Norm                             Add & Norm
  |                                         |
Output                                Feed-forward network
                                            |
                                        Add & Norm
                                            |
                                          Output
```

**Slide reference:** page 10.

------------------------------------------------------------------------

# 8. Self-Attention and Multi-Head Attention

## 8.1 Self-attention

The slides state that self-attention determines which words in a
sentence are most relevant to each other using scaled dot-product
attention.

Each word in a sequence is mapped to three vectors:

-   **Query (Q)**
-   **Key (K)**
-   **Value (V)**

The scaled dot-product attention formula is:

\[ `\boxed{
\operatorname{Attention}(Q,K,V)
=
\operatorname{softmax}
\left(
\frac{QK^T}{\sqrt{d_k}}
\right)V
}`{=tex} \]

The scores determine how much attention each word should pay to the
others.

### ASCII diagram: Q, K, V attention

``` text
Token representations
        |
        +-------------------+-------------------+
        |                   |                   |
        v                   v                   v
      Query Q             Key K              Value V
        |                   |                   |
        +--------- QK^T ----+                   |
                  |                              
                  v
             Divide by
              sqrt(dk)
                  |
                  v
               Softmax
                  |
                  v
          Attention weights
                  |
                  +--------------------------+
                                             |
                                             v
                                      Multiply by V
                                             |
                                             v
                                      Attention output
```

## 8.2 Multi-head attention

Instead of one attention mechanism, Transformers use multiple attention
heads running in parallel. Each head can capture different relationships
or patterns in the data.

### ASCII diagram: multi-head attention (conceptual)

``` text
                    Input representations
                            |
          +-----------------+-----------------+
          |                 |                 |
          v                 v                 v
      +-------+         +-------+         +-------+
      | Head 1|         | Head 2|   ...   | Head h|
      +-------+         +-------+         +-------+
          |                 |                 |
          +-----------------+-----------------+
                            |
                      Combined output
```

**Numerical boundary:** the slides explain multiple heads conceptually,
but do not provide the equations for splitting dimensions into heads,
concatenating head outputs, or applying an output projection. Do not
assume those are slide-provided numerical questions.

**Slide reference:** page 11.

------------------------------------------------------------------------

# 9. Positional Encoding, Feed-Forward Network, Add & Norm

## 9.1 Positional encoding

Unlike RNNs, Transformers do not inherently understand word order
because they process data in parallel. Positional encodings are added to
token embeddings to provide information about each token's position in
the sequence.

### ASCII diagram

``` text
Token embedding       Positional encoding
      |                       |
      +-----------+-----------+
                  |
                  v
             Combined input
                  |
                  v
          Transformer layer
```

**The slide does not provide a sine/cosine positional-encoding formula
or a numerical positional-encoding example.**

## 9.2 Position-wise feed-forward network (FFN)

The slides describe the FFN as two linear transformations with a ReLU
activation, applied independently to each sequence position.

\[ `\boxed{
\operatorname{FFN}(x)
=
\operatorname{ReLU}(xW_1+b_1)W_2+b_2
}`{=tex} \]

For elementwise ReLU:

\[ `\operatorname{ReLU}`{=tex}(z)\_i=`\max`{=tex}(0,z_i) \]

The FFN refines the encoded representation at each position.

### ASCII diagram

``` text
Input x
   |
   v
Linear transform: xW1 + b1
   |
   v
ReLU activation
   |
   v
Linear transform: (...)W2 + b2
   |
   v
FFN output
```

## 9.3 Add & Norm

Each Transformer sub-layer, such as self-attention and the FFN, is
followed by an Add & Norm step.

-   **Residual connection (Add):** the layer input is added to its
    output. The slides say this helps preserve information and prevents
    vanishing gradients in deep networks.
-   **Layer normalization (Norm):** the combined output is normalized to
    stabilize training and improve convergence.

### ASCII diagram

``` text
                 +----------------------+
                 |                      |
Input x ---------+-----> Sub-layer ------+----+
                 |                           |
                 +---------------------------+
                                             v
                                         Add result
                                             |
                                             v
                                      Layer normalization
                                             |
                                             v
                                          Output
```

**Numerical boundary:** the slides do not provide the
layer-normalization equation or a numerical Add & Norm example.

**Slide reference:** page 12.

------------------------------------------------------------------------

# 10. Three Places Where Transformers Apply Attention

## 10.1 Encoder self-attention

-   Q, K, V all come from the encoder's previous layer.
-   Every word can attend to every other word in the input.
-   This helps the encoder understand full context and long-range
    meaning.

``` text
Encoder previous layer
          |
       Q, K, V
          |
          v
 Full self-attention
 Every input token can attend
 to every other input token
```

## 10.2 Decoder self-attention (masked)

-   Q, K, V all come from the decoder's previous layer.
-   Future tokens are masked / blocked.
-   Each position sees only previous tokens.
-   This keeps decoding autoregressive: the model predicts one word at a
    time.

``` text
Decoder previous layer
          |
       Q, K, V
          |
          v
    Masked self-attention

Position 1: sees token 1
Position 2: sees tokens 1–2
Position 3: sees tokens 1–3
Future positions are blocked.
```

## 10.3 Encoder--decoder attention

-   Queries come from the decoder.
-   Keys and Values come from the encoder output.
-   The decoder can look at important parts of the input sentence while
    generating output.

``` text
Decoder states -----------------> Q
                                   |
                                   v
                              Cross-attention
                                   ^
                                   |
Encoder output ----------------> K, V
                                   |
                                   v
                         Context for decoder
```

Together, these attention types allow the Transformer to read the input
and then generate outputs step by step with full context.

**Slide reference:** page 13.

------------------------------------------------------------------------

# 11. Major LLM Models, Applications and Limitations

## 11.1 Models listed in the slides

-   **BERT:** Bidirectional Encoder Representations from Transformers.
-   **RoBERTa:** Robustly Optimized BERT Approach.
-   **GPT:** Generative Pre-trained Transformer.
-   **BART:** Bidirectional and Auto-Regressive Transformers.
-   **T5:** Text-to-Text Transfer Transformer.
-   **LLaMA:** Large Language Model AI.

## 11.2 Applications listed

-   NLP tasks: machine translation, text summarization, named entity
    recognition and sentiment analysis.
-   Speech recognition: audio signals converted into transcribed text.
-   Computer vision: image classification, object detection and image
    generation.
-   Recommendation systems: personalized recommendations based on user
    preferences.
-   Text and music generation.

## 11.3 Limitations listed

-   Require high computational power and are expensive to train.
-   Consume large memory, especially for long sequences.
-   Need large datasets to perform well.
-   Can behave like a black box, reducing interpretability.
-   Risk of overfitting if not properly regularized.

**Slide references:** pages 14--15.

------------------------------------------------------------------------

# 12. Conclusion and Way Forward

The slides state:

-   Transformers succeeded because they align well with modern parallel
    computing architectures.
-   Replacing sequential state dependencies with attention matrices made
    training across internet-scale data possible.
-   Open problems include reducing the (`\mathcal{O}`{=tex}(N\^2))
    computation associated with an (N`\times `{=tex}N) attention matrix,
    moving from probabilistic generation to verified deterministic
    reasoning, and reducing power requirements.

The slide mentions hybrid architectures combining sequential approaches
and Transformers, such as Mamba and State Space Models, as examples in
the open-problem discussion.

**Slide reference:** page 16.

------------------------------------------------------------------------

# 13. Complete Formula Sheet

This section collects the numerical equations actually present in the
slides.

## Formula 1 --- LSTM recurrent hidden-state expression (page 8)

\[ h_t=`\tanh`{=tex}(W_hh\_{t-1}+W_xx_t) \]

This appears on the slide as part of the recurrent-model explanation.
The slide does not provide numerical values for the weights or a
gate-by-gate LSTM calculation.

## Formula 2 --- Dot-product attention score (page 6)

\[ s\_{ij} = `\operatorname{score}`{=tex}(h^d\_{i-1},h^e_j) =
h^d\_{i-1}`\cdot `{=tex}h^e_j \]

## Formula 3 --- Softmax attention weights (page 6)

\[ `\alpha`{=tex}*{ij} = `\operatorname{softmax}`{=tex}(s*{ij}) =
`\frac{e^{s_{ij}}}{\sum_k e^{s_{ik}}}`{=tex} \]

## Formula 4 --- Context vector (page 6)

\[ c_i=`\sum`{=tex}*j`\alpha`{=tex}*{ij}h\^e_j \]

## Formula 5 --- Scaled dot-product attention (page 11)

\[ `\operatorname{Attention}`{=tex}(Q,K,V) =
`\operatorname{softmax}`{=tex} `\left`{=tex}(
`\frac{QK^T}{\sqrt{d_k}}`{=tex} `\right`{=tex})V \]

## Formula 6 --- Feed-forward network (page 12)

\[ `\operatorname{FFN}`{=tex}(x) =
`\operatorname{ReLU}`{=tex}(xW_1+b_1)W_2+b_2 \]

## Formula 7 --- ReLU used in the FFN

\[ `\operatorname{ReLU}`{=tex}(z_i)=`\max`{=tex}(0,z_i) \]

The slides name ReLU but do not separately print this scalar definition;
it is the standard mathematical meaning of the activation named in the
slide.

## Formula 8 --- Complexity per layer (page 9)

\[ C\_{`\mathrm{LSTM}`{=tex}}=`\mathcal{O}`{=tex}(N d\^2) \]

\[ C\_{`\mathrm{Transformer}`{=tex}}=`\mathcal{O}`{=tex}(N\^2d) \]

## Formula 9 --- Sequential operations and maximum path length (page 9)

\[
```{=tex}
\begin{aligned}
\text{Sequential operations}_{\mathrm{LSTM}}&=\mathcal{O}(N)\\
\text{Sequential operations}_{\mathrm{Transformer}}&=\mathcal{O}(1)\\
\text{Maximum path}_{\mathrm{LSTM}}&=\mathcal{O}(N)\\
\text{Maximum path}_{\mathrm{Transformer}}&=\mathcal{O}(1)
\end{aligned}
```
\]

## Formula 10 --- Attention matrix size (page 16)

\[ `\text{Attention matrix shape}`{=tex}=N`\times `{=tex}N \]

\[ `\text{Number of matrix entries}`{=tex}=N\^2 \]

------------------------------------------------------------------------

# 14. All Numerical Problem Types Supported by the Slides

The following are the numerical patterns that can be constructed from
the equations and quantitative comparisons in this slide deck.

  -----------------------------------------------------------------------------------------------------------------
                           No. Numerical problem type Slide formula / idea
  ---------------------------- ---------------------- -------------------------------------------------------------
                             1 Dot product between    (s=q`\cdot `{=tex}h)
                               decoder and encoder    
                               hidden states          

                             2 Calculate several      Dot product at each encoder position
                               attention scores       

                             3 Convert scores to      Softmax
                               attention weights      

                             4 Check that attention   (`\sum`{=tex}\_j`\alpha`{=tex}\_j=1)
                               weights sum to one     

                             5 Calculate a context    (c=`\sum`{=tex}\_j`\alpha`{=tex}\_jh_j)
                               vector                 

                             6 Full attention         Score (`\rightarrow`{=tex}) softmax (`\rightarrow`{=tex})
                               calculation            weighted sum

                             7 Calculate (QK\^T)      Matrix multiplication

                             8 Scale scores by        Divide (QK\^T) by (`\sqrt{d_k}`{=tex})
                               (`\sqrt{d_k}`{=tex})   

                             9 Calculate              Softmax after scaling
                               scaled-attention       
                               weights                

                            10 Multiply attention     Weighted value combination
                               weights by (V)         

                            11 Full scaled            (`\operatorname{softmax}`{=tex}(QK\^T/`\sqrt{d_k}`{=tex})V)
                               dot-product attention  

                            12 Evaluate an FFN        Linear (`\rightarrow`{=tex}) ReLU (`\rightarrow`{=tex})
                                                      linear

                            13 Calculate LSTM         (Nd\^2)
                               complexity expression  

                            14 Calculate Transformer  (N\^2d)
                               complexity expression  

                            15 Compare the two        Ratio / comparison
                               complexity expressions 

                            16 Calculate complexity   Linear versus quadratic dependence on (N)
                               growth when (N)        
                               changes                

                            17 Calculate attention    (N`\times `{=tex}N), (N\^2)
                               matrix dimensions and  
                               entries                

                            18 Check matrix           Compatible matrix multiplication shapes
                               dimensions in          
                               attention              
  -----------------------------------------------------------------------------------------------------------------

**Important:** The values obtained by substituting into
big-(`\mathcal{O}`{=tex}) expressions are arithmetic comparisons of the
displayed expressions, not exact measured execution times.

------------------------------------------------------------------------

# 15. Worked Numerical Examples

## Type 1 --- Dot-product attention scores

**Question:** Let the decoder state be

\[ q=\[1,2\] \]

and encoder states be

\[ h_1=\[2,0\],`\quad `{=tex}h_2=\[1,3\],`\quad `{=tex}h_3=\[-1,2\]. \]

Calculate each attention score.

**Solution:**

\[ s_1=q`\cdot `{=tex}h_1=(1)(2)+(2)(0)=2 \]

\[ s_2=q`\cdot `{=tex}h_2=(1)(1)+(2)(3)=7 \]

\[ s_3=q`\cdot `{=tex}h_3=(1)(-1)+(2)(2)=3 \]

\[ `\boxed{\mathbf{s}=[2,7,3]}`{=tex} \]

The largest raw score is at encoder position 2.

## Type 2 --- Softmax normalization

**Question:** Convert the scores

\[ `\mathbf{s}`{=tex}=\[0,1,2\] \]

into attention weights.

**Solution:**

\[
e^0=1,`\quad `{=tex}e^1`\approx2.7183`{=tex},`\quad `{=tex}e\^2`\approx7.3891`{=tex}
\]

\[ D=1+2.7183+7.3891=11.1074 \]

\[ `\alpha`{=tex}\_1=`\frac{1}{11.1074}`{=tex}`\approx0.0900`{=tex} \]

\[ `\alpha`{=tex}\_2=`\frac{2.7183}{11.1074}`{=tex}`\approx0.2447`{=tex}
\]

\[ `\alpha`{=tex}\_3=`\frac{7.3891}{11.1074}`{=tex}`\approx0.6652`{=tex}
\]

\[ `\boxed{\boldsymbol{\alpha}\approx[0.0900,0.2447,0.6652]}`{=tex} \]

Check:

\[ 0.0900+0.2447+0.6652`\approx1`{=tex} \]

## Type 3 --- Context vector

**Question:** Given

\[ `\boldsymbol{\alpha}`{=tex}=\[0.2,0.3,0.5\] \]

and

\[ h_1=\[1,0\],`\quad `{=tex}h_2=\[0,2\],`\quad `{=tex}h_3=\[2,1\], \]

calculate the context vector.

**Solution:**

\[ c=0.2\[1,0\]+0.3\[0,2\]+0.5\[2,1\] \]

First component:

\[ c_1=0.2(1)+0.3(0)+0.5(2)=1.2 \]

Second component:

\[ c_2=0.2(0)+0.3(2)+0.5(1)=1.1 \]

\[ `\boxed{c=[1.2,1.1]}`{=tex} \]

## Type 4 --- Full dot-product attention: score, softmax, context

**Question:** Given

\[ q=\[1,0\],`\quad `{=tex}h_1=\[1,0\],`\quad `{=tex}h_2=\[0,1\], \]

calculate the attention scores, weights and context vector.

**Step 1: Scores**

\[ s_1=q`\cdot `{=tex}h_1=1,`\qquad `{=tex}s_2=q`\cdot `{=tex}h_2=0 \]

**Step 2: Softmax**

\[ `\alpha`{=tex}\_1=`\frac{e^1}{e^1+e^0}`{=tex}`\approx0.7311`{=tex} \]

\[ `\alpha`{=tex}\_2=`\frac{e^0}{e^1+e^0}`{=tex}`\approx0.2689`{=tex} \]

**Step 3: Context**

\[ c=0.7311\[1,0\]+0.2689\[0,1\] \]

\[ `\boxed{c=[0.7311,0.2689]}`{=tex} \]

## Type 5 --- Scaled dot-product attention

**Question:** A single query and two keys are:

\[ Q=\[1,0\] \]

\[ K=
```{=tex}
\begin{bmatrix}
1&0\\
0&1
\end{bmatrix}
```
, `\qquad`{=tex} V=
```{=tex}
\begin{bmatrix}
2&0\\
0&4
\end{bmatrix}
```
, `\qquad `{=tex}d_k=1. \]

Calculate the attention output.

**Step 1: Calculate (QK\^T)**

\[ QK\^T=\[1,0\]
```{=tex}
\begin{bmatrix}
1&0\\
0&1
\end{bmatrix}
```
=\[1,0\] \]

**Step 2: Scale**

\[ `\sqrt{d_k}`{=tex}=`\sqrt{1}`{=tex}=1 \]

\[ `\frac{QK^T}{\sqrt{d_k}}`{=tex}=\[1,0\] \]

**Step 3: Softmax**

\[ `\operatorname{softmax}`{=tex}(\[1,0\])
`\approx[0.7311,0.2689]`{=tex}\]

**Step 4: Multiply by (V)**

\[ \[0.7311,0.2689\]
```{=tex}
\begin{bmatrix}
2&0\\
0&4
\end{bmatrix}
```
\]

\[ =0.7311\[2,0\]+0.2689\[0,4\] \]

\[ `\boxed{\text{Output}\approx[1.4622,1.0756]}`{=tex} \]

### Variant: change (d_k) to 4

\[ `\sqrt{d_k}`{=tex}=`\sqrt{4}`{=tex}=2 \]

\[ `\frac{QK^T}{\sqrt{d_k}}`{=tex}=\[0.5,0\] \]

The scaling is applied **before** softmax.

## Type 6 --- Feed-forward network (FFN)

**Question:** Use row-vector convention. Given

\[ x=\[1,2\] \]

\[ W_1=
```{=tex}
\begin{bmatrix}
1&-1\\
2&1
\end{bmatrix}
```
, `\quad`{=tex} b_1=\[0,-1\] \]

\[ W_2=
```{=tex}
\begin{bmatrix}
1&2\\
-1&1
\end{bmatrix}
```
, `\quad`{=tex} b_2=\[1,0\], \]

calculate

\[
`\operatorname{FFN}`{=tex}(x)=`\operatorname{ReLU}`{=tex}(xW_1+b_1)W_2+b_2.
\]

**Step 1: First linear transformation**

\[ xW_1=\[1,2\]
```{=tex}
\begin{bmatrix}
1&-1\\
2&1
\end{bmatrix}
```
=\[5,1\] \]

**Step 2: Add bias**

\[ xW_1+b_1=\[5,1\]+\[0,-1\]=\[5,0\] \]

**Step 3: Apply ReLU**

\[ `\operatorname{ReLU}`{=tex}(\[5,0\])=\[5,0\] \]

**Step 4: Second linear transformation**

\[ \[5,0\]W_2 = \[5,0\]
```{=tex}
\begin{bmatrix}
1&2\\
-1&1
\end{bmatrix}
```
=\[5,10\] \]

**Step 5: Add second bias**

\[ \[5,10\]+\[1,0\]=\[6,10\] \]

\[ `\boxed{\operatorname{FFN}(x)=[6,10]}`{=tex} \]

## Type 7 --- LSTM and Transformer complexity expressions

**Question:** Let (N=100) and (d=64). Calculate the arithmetic values of
the complexity expressions shown in the slides.

LSTM expression:

\[ Nd^2=100(64)^2 \]

\[ =100(4096)=`\boxed{409\,600}`{=tex} \]

Transformer self-attention expression:

\[ N^2d=(100)^2(64) \]

\[ =10,000(64)=`\boxed{640\,000}`{=tex} \]

Ratio of the substituted expressions:

\[ `\frac{640\,000}{409\,600}`{=tex}=`\boxed{1.5625}`{=tex} \]

**Interpretation:** For these values, the Transformer expression is
1.5625 times the LSTM expression. This is not a guaranteed measured
runtime ratio.

## Type 8 --- Attention matrix size

**Question:** For sequence length (N=128), calculate the shape and
number of entries of the attention matrix.

\[ `\text{Shape}`{=tex}=N`\times `{=tex}N=128`\times128`{=tex} \]

\[ `\text{Entries}`{=tex}=N^2=128^2=`\boxed{16\,384}`{=tex} \]

## Type 9 --- Growth when sequence length doubles

If sequence length changes from (N) to (2N), while (d) stays constant:

LSTM expression:

\[ `\frac{(2N)d^2}{Nd^2}`{=tex}=2 \]

So it grows by a factor of:

\[ `\boxed{2}`{=tex} \]

Transformer expression:

\[ `\frac{(2N)^2d}{N^2d}`{=tex}=4 \]

So it grows by a factor of:

\[ `\boxed{4}`{=tex} \]

The attention matrix entries also grow by a factor of 4.

## Type 10 --- Matrix dimension checks

For the scaled attention expression:

\[ `\operatorname{softmax}`{=tex}(QK\^T)V \]

Suppose:

\[ Q`\in`{=tex}`\mathbb{R}`{=tex}\^{m`\times `{=tex}d_k},`\quad`{=tex}
K`\in`{=tex}`\mathbb{R}`{=tex}\^{n`\times `{=tex}d_k},`\quad`{=tex}
V`\in`{=tex}`\mathbb{R}`{=tex}\^{n`\times `{=tex}d_v} \]

Then:

\[ K^T`\in`{=tex}`\mathbb{R}`{=tex}^{d_k`\times `{=tex}n} \]

\[ QK^T`\in`{=tex}`\mathbb{R}`{=tex}^{m`\times `{=tex}n} \]

Softmax preserves the score matrix dimensions:

\[
`\operatorname{softmax}`{=tex}(QK^T)`\in`{=tex}`\mathbb{R}`{=tex}^{m`\times `{=tex}n}
\]

Final output:

\[ (m`\times `{=tex}n)(n`\times `{=tex}d_v)=m`\times `{=tex}d_v \]

\[ `\boxed{\text{Attention output shape}=m\times d_v}`{=tex} \]

------------------------------------------------------------------------

# 16. Practice Question Bank

**Instructions:** Use the equations in the formula sheet. Round softmax
values to four decimal places.

## A. Dot-product scores

**Q1.** Let (q=\[2,1\]), (h_1=\[1,0\]), (h_2=\[0,2\]), and
(h_3=\[1,1\]). Calculate all three scores.

**Q2.** Let (q=\[-1,2\]), (h_1=\[2,1\]), (h_2=\[-1,0\]), and
(h_3=\[0,3\]). Calculate all scores and identify the largest.

## B. Softmax

**Q3.** Convert scores (\[1,2,0\]) into attention weights.

**Q4.** Convert scores (\[0,0,0,0\]) into attention weights.

## C. Context vector

**Q5.** Given weights (\[0.6,0.4\]), (h_1=\[1,2\]), (h_2=\[3,0\]), find
(c).

**Q6.** Given weights (\[0.2,0.3,0.5\]), (h_1=\[1,1\]), (h_2=\[2,0\]),
(h_3=\[0,4\]), find (c).

## D. Full attention calculation

**Q7.** Given (q=\[1,1\]), (h_1=\[1,0\]), and (h_2=\[0,1\]), find
scores, softmax weights and context vector.

**Q8.** Given (q=\[1,0\]), (h_1=\[1,0\]), (h_2=\[2,0\]), and
(h_3=\[0,1\]), find scores, weights and context vector.

## E. Scaled dot-product attention

**Q9.** Let (Q=\[1,1\]), with rows of (K) equal to (\[1,0\]) and
(\[0,1\]), and (d_k=1). Find (QK\^T) and the scaled scores.

**Q10.** Repeat Q9 with (d_k=4). Find the scaled scores.

**Q11.** Let (Q=\[1,0\]), (K) have rows (\[1,0\]), (\[0,1\]), (V) have
rows (\[1,2\]), (\[3,4\]), and (d_k=1). Find the attention output.

## F. Feed-forward network

**Q12.** Given

\[ x=\[1,1\],`\quad`{=tex} W_1=
```{=tex}
\begin{bmatrix}1&0\\0&1\end{bmatrix}
```
, `\quad `{=tex}b_1=\[-1,1\], \]

\[ W_2=
```{=tex}
\begin{bmatrix}1&2\\2&1\end{bmatrix}
```
, `\quad `{=tex}b_2=\[0,1\], \]

calculate (`\operatorname{FFN}`{=tex}(x)).

**Q13.** Given

\[ x=\[2,-1\],`\quad`{=tex} W_1=
```{=tex}
\begin{bmatrix}1&1\\-1&2\end{bmatrix}
```
, `\quad `{=tex}b_1=\[0,0\], \]

\[ W_2=
```{=tex}
\begin{bmatrix}1&0\\0&2\end{bmatrix}
```
, `\quad `{=tex}b_2=\[1,-1\], \]

calculate (`\operatorname{FFN}`{=tex}(x)).

## G. Complexity

**Q14.** For (N=50), (d=32), calculate (Nd\^2) and (N\^2d).

**Q15.** For (N=200), (d=128), calculate (Nd\^2) and (N\^2d).

**Q16.** If (N) triples and (d) remains unchanged, by what factor do
(Nd\^2) and (N\^2d) grow?

**Q18.** If (N) changes from 100 to 300 and (d) is fixed, calculate the
growth factors for both expressions.

## H. Attention matrix and dimensions

**Q17.** For (N=64), give the attention matrix shape and number of
entries. Repeat for (N=256) and state the growth factor.

**Q19.** (Q) is (5`\times8`{=tex}), (K) is (12`\times8`{=tex}), and (V)
is (12`\times6`{=tex}). Give the dimensions of (K\^T), (QK\^T), the
softmax result, and the final output.

**Q20.** (Q) is (3`\times4`{=tex}), (K) is (7`\times4`{=tex}), and (V)
is (7`\times10`{=tex}). Find the attention score matrix and output
matrix dimensions.

------------------------------------------------------------------------

# 17. Answer Key with Calculations

## Q1

\[ s_1=2(1)+1(0)=2 \]

\[ s_2=2(0)+1(2)=2 \]

\[ s_3=2(1)+1(1)=3 \]

\[ `\boxed{[2,2,3]}`{=tex} \]

## Q2

\[ s_1=(-1)(2)+2(1)=0 \]

\[ s_2=(-1)(-1)+2(0)=1 \]

\[ s_3=(-1)(0)+2(3)=6 \]

\[ `\boxed{[0,1,6]}`{=tex} \]

Largest score: position 3.

## Q3

\[ `\operatorname{softmax}`{=tex}(\[1,2,0\])
`\approx`{=tex}`\boxed{[0.2447,0.6652,0.0900]}`{=tex} \]

## Q4

All four scores are equal, so each weight is:

\[ `\boxed{[0.25,0.25,0.25,0.25]}`{=tex} \]

## Q5

\[ c=0.6\[1,2\]+0.4\[3,0\] \]

\[ =\[0.6,1.2\]+\[1.2,0\] \]

\[ `\boxed{c=[1.8,1.2]}`{=tex} \]

## Q6

\[ c=0.2\[1,1\]+0.3\[2,0\]+0.5\[0,4\] \]

\[ =\[0.2,0.2\]+\[0.6,0\]+\[0,2\] \]

\[ `\boxed{c=[0.8,2.2]}`{=tex} \]

## Q7

\[ s_1=1,`\quad `{=tex}s_2=1 \]

\[ `\boldsymbol{\alpha}`{=tex}=\[0.5,0.5\] \]

\[ c=0.5\[1,0\]+0.5\[0,1\] \]

\[ `\boxed{c=[0.5,0.5]}`{=tex} \]

## Q8

\[ `\mathbf{s}`{=tex}=\[1,2,0\] \]

\[ `\boldsymbol{\alpha}`{=tex}`\approx[0.2447,0.6652,0.0900]`{=tex}\]

\[ c=0.2447\[1,0\]+0.6652\[2,0\]+0.0900\[0,1\] \]

\[ `\boxed{c\approx[1.5751,0.0900]}`{=tex} \]

## Q9

\[ QK\^T=\[1,1\] \]

\[ `\sqrt{d_k}`{=tex}=`\sqrt{1}`{=tex}=1 \]

\[ `\boxed{\text{Scaled scores}=[1,1]}`{=tex} \]

## Q10

\[ QK\^T=\[1,1\],`\qquad `{=tex}`\sqrt{d_k}`{=tex}=`\sqrt{4}`{=tex}=2 \]

\[ `\boxed{\text{Scaled scores}=[0.5,0.5]}`{=tex} \]

## Q11

\[ QK\^T=\[1,0\] \]

\[ `\boldsymbol{\alpha}`{=tex}=`\operatorname{softmax}`{=tex}(\[1,0\])
`\approx[0.7311,0.2689]`{=tex}\]

\[ `\text{Output}`{=tex} =0.7311\[1,2\]+0.2689\[3,4\] \]

\[ `\boxed{\text{Output}\approx[1.5378,2.5378]}`{=tex} \]

## Q12

\[ xW_1=\[1,1\] \]

\[ xW_1+b_1=\[1,1\]+\[-1,1\]=\[0,2\] \]

\[ `\operatorname{ReLU}`{=tex}(\[0,2\])=\[0,2\] \]

\[ \[0,2\]W_2=\[4,2\] \]

\[ \[4,2\]+\[0,1\]=`\boxed{[4,3]}`{=tex} \]

## Q13

\[ xW_1=\[2,-1\]
```{=tex}
\begin{bmatrix}1&1\\-1&2\end{bmatrix}
```
=\[3,0\] \]

\[ `\operatorname{ReLU}`{=tex}(\[3,0\])=\[3,0\] \]

\[ \[3,0\]W_2=\[3,0\] \]

\[ \[3,0\]+\[1,-1\]=`\boxed{[4,-1]}`{=tex} \]

## Q14

\[ Nd^2=50(32)^2=50(1024)=`\boxed{51\,200}`{=tex} \]

\[ N^2d=50^2(32)=2500(32)=`\boxed{80\,000}`{=tex} \]

## Q15

\[ Nd^2=200(128)^2=200(16,384)=`\boxed{3\,276\,800}`{=tex} \]

\[ N^2d=200^2(128)=40,000(128)=`\boxed{5\,120\,000}`{=tex} \]

## Q16

For (N`\rightarrow`{=tex}3N):

\[ Nd^2`\rightarrow`{=tex}3Nd^2 \]

Growth factor for LSTM expression:

\[ `\boxed{3}`{=tex} \]

\[ N^2d`\rightarrow`{=tex}(3N)^2d=9N\^2d \]

Growth factor for Transformer expression:

\[ `\boxed{9}`{=tex} \]

## Q17

For (N=64):

\[
64`\times64`{=tex},`\qquad 64`{=tex}\^2=`\boxed{4096\text{ entries}}`{=tex}
\]

For (N=256):

\[
256`\times256`{=tex},`\qquad 256`{=tex}\^2=`\boxed{65\,536\text{ entries}}`{=tex}
\]

Since (N) becomes four times larger:

\[ `\frac{256^2}{64^2}`{=tex}=4\^2=`\boxed{16}`{=tex} \]

## Q18

\[ `\frac{300}{100}`{=tex}=3 \]

LSTM expression growth:

\[ `\boxed{3\times}`{=tex} \]

Transformer expression growth:

\[ `\boxed{3^2=9\times}`{=tex} \]

## Q19

\[
Q:5`\times8`{=tex},`\quad `{=tex}K:12`\times8`{=tex},`\quad `{=tex}V:12`\times6`{=tex}
\]

\[ K\^T:8`\times12`{=tex} \]

\[ QK\^T:(5`\times8`{=tex})(8`\times12`{=tex})=5`\times12`{=tex} \]

Softmax result:

\[ 5`\times12`{=tex} \]

Final output:

\[ (5`\times12`{=tex})(12`\times6`{=tex})=`\boxed{5\times6}`{=tex} \]

## Q20

\[
Q:3`\times4`{=tex},`\quad `{=tex}K:7`\times4`{=tex},`\quad `{=tex}V:7`\times10`{=tex}
\]

\[ K\^T:4`\times7`{=tex} \]

\[ QK\^T:(3`\times4`{=tex})(4`\times7`{=tex})=3`\times7`{=tex} \]

Softmax score matrix:

\[ 3`\times7`{=tex} \]

Final output:

\[ (3`\times7`{=tex})(7`\times10`{=tex})=`\boxed{3\times10}`{=tex} \]

------------------------------------------------------------------------

# 18. What the Slides Do Not Specify Numerically

The following topics are present conceptually, but the uploaded slides
do not provide enough numerical formulas or parameters to create
slide-grounded numerical exercises for them:

1.  **Positional encoding:** no sine/cosine positional-encoding
    equations or numerical example are supplied.
2.  **Multi-head attention:** no numerical formula for splitting
    dimensions into heads, concatenating head outputs, or output
    projection is supplied.
3.  **Residual addition and layer normalization:** the ideas are
    described, but no layer-normalization equation or numerical
    parameters are supplied.
4.  **LSTM gates:** the encoder--decoder diagram shows LSTM states, but
    no gate equations or gate parameter values are supplied.
5.  **Model parameter counts:** no parameter-count formulas are given
    for BERT, GPT, T5, or the other named models.
6.  **Exact runtime and memory:** the slides give asymptotic complexity
    expressions and the (N`\times `{=tex}N) attention matrix, not a
    measured runtime or a complete memory-usage formula.

## Final exam checklist

-   [ ] Explain the encoder, context vector and decoder.
-   [ ] Draw the basic encoder--decoder diagram.
-   [ ] Explain the single-context-vector information bottleneck.
-   [ ] Explain why attention is introduced.
-   [ ] Calculate dot-product attention scores.
-   [ ] Convert scores to softmax weights.
-   [ ] Calculate the weighted context vector.
-   [ ] Solve a complete score--softmax--context problem.
-   [ ] Apply scaled dot-product attention using (Q), (K), (V), and
    (d_k).
-   [ ] Evaluate the slide's FFN equation.
-   [ ] Compare (Nd\^2) and (N\^2d).
-   [ ] Calculate growth factors when sequence length changes.
-   [ ] Calculate the dimensions and number of entries of an
    (N`\times `{=tex}N) attention matrix.
-   [ ] Check the matrix dimensions in (QK\^T) and
    (`\operatorname{softmax}`{=tex}(QK\^T)V).
-   [ ] Explain encoder self-attention, masked decoder self-attention
    and encoder--decoder attention.
-   [ ] Distinguish encoder-only, decoder-only and encoder--decoder
    Transformer variants.

------------------------------------------------------------------------

**End of Week 13 slide-only study pack.**
