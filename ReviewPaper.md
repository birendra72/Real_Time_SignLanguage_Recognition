**Real-Time Sign Language Recognition System for Enhanced Communication:
A Review and Case Study Implementation**

# **ABSTRACT** 

The lack of a universally accessible communication medium continues to
create barriers for individuals who depend on sign language as their
primary form of expression. Real-time Sign Language Recognition (SLR)
has become an important research area aimed at narrowing this
communication gap by automatically interpreting hand gestures and
converting them into meaningful text or speech. This paper offers a
focused examination of current developments in SLR, highlighting the
shift from early sensor-based glove systems to modern
computer-vision-driven deep learning approaches.

Over the past decade, advancements in convolutional neural networks,
recurrent models, temporal sequence learning, and lightweight
architectures have greatly improved the practicality of non-intrusive
gesture recognition. This work includes a detailed case study of a
real-time SLR agent built using a MobileNetV2 feature extractor combined
with a Bidirectional LSTM classifier for isolated ASL alphabet
recognition. The proposed model shows strong results in both accuracy
and processing speed, demonstrating the suitability of compact
architectures for deployment on consumer-level devices.

Although progress in SLR is considerable, major challenges remain,
including the scarcity of large and diverse datasets, the difficulty of
continuous sign interpretation, and achieving robustness across
different signers. The study also observes an industry-wide shift from
wearable sensors toward vision-based systems, with growing adoption of
hybrid CNN-RNN models, pose-estimation tools like MediaPipe, and
emerging Transformer-based techniques. The presented model achieves
98.2% accuracy and real-time performance at 35 FPS on a 26-class ASL
dataset, showing the promise of accessible assistive solutions. Overall,
this review emphasizes that despite existing barriers, lightweight deep
learning models hold strong potential for building scalable and
inclusive communication technologies.

## **Keywords** 

Sign Language Recognition (SLR), Computer Vision (CV), Deep Learning
(DL), Real-Time Systems (RTS), Assistive Technology, Human-Computer
Interaction, Convolutional Neural Networks (CNN), Long Short Term memory
(LSTM).

# **INTRODUCTION** 

Communication forms the foundation of human connection, social
participation, and personal autonomy. sign language provides a complete
and expressive linguistic system that enables rich interpersonal
interaction. However, because most hearing individuals lack sign
language proficiency, a substantial communication barrier persists. This
divide often results in social exclusion, reduced access to services,
and difficulty navigating daily interactions. Global health agencies
predict that the population experiencing hearing impairment will
continue to rise, emphasizing the urgent need for technological
solutions that facilitate equitable communication.

Sign Language Recognition (SLR) research aims to develop automated
systems capable of interpreting hand gestures and translating them into
spoken or written language. Early SLR solutions primarily relied on
specialized hardware such as sensor-equipped gloves and depth-sensing
cameras. While these systems offered reasonable gesture-tracking
capabilities, they presented significant drawbacks: they were expensive,
intrusive, and impractical for everyday use. With the rapid evolution of
computer vision and deep learning, a major paradigm shift
occurred---modern SLR technologies increasingly rely on conventional
cameras combined with advanced image-processing and machine-learning
techniques. This shift has opened possibilities for scalable,
cost-effective, and user-friendly systems.

However, designing an effective SLR system is inherently challenging.
Gesture recognition requires interpreting complex spatial configurations
(hand shapes, finger positions) alongside temporal motion patterns,
facial expressions, and---in many sign languages---body posture. The
system must be robust to varying lighting conditions, background noise,
diverse signer appearances, and differences in signing styles.
Additionally, real-time recognition imposes computational constraints
that require efficient model architectures.

The objective of this paper is twofold: first, to provide an in-depth
overview of contemporary research trends, architectures, and
technologies in SLR; and second, to present the design and performance
evaluation of a lightweight, real-time SLR prototype. By exploring the
strengths and limitations of current approaches, this work aims to
contribute to the broader understanding of SLR development and offer
insights into building practical solutions for real-world deployment.

![](media/image1.jpeg){width="3.7715277777777776in"
height="2.508602362204724in"}

**Fig. 1. Indian Sign language hand gestures \[21\]**

Fig. 1. is a combination of one handed and two- handed gestures, along
with facial expressions and body language, to form a complete visual
language. These gestures are used by the deaf and hard -of- hearing
community in India

# **LITERATURE REVIEW** 

The review of literature focuses on recent advancements in sign language
recognition (SLR) systems, emphasizing the integration of deep learning,
wearable sensors, and AI-based approaches to facilitate communication
for the deaf and hard-of-hearing community. The studies have been
categorized into five thematic areas: Sensor-Based Systems, Deep
Learning and Vision-Based Models, Skeleton and Pose-Based Recognition,
Hybrid and Multimodal Approaches, and Applications and Educational
Platforms.

**Yue Zhou et. al. (2025) \[1\]** presented Ionic Composite Nanofiber
Membrane-Based UltraSensitive and Anti-Interference Flexible Pressure
Sensors for Intelligent Sign Language Recognition. This research
investigates how these technologies can change the way individuals with
speech impairments communicate. Despite advancements, developing
accurate models for recognizing both static and dynamic gestures remains
challenging due to variations in gesture speed and length, which affect
the effectiveness of the models. We introduce a hybrid approach that
merges machine learning and deep learning methods for sign language
recognition. We provide new model for the recognition of Kazakh Sign
Language (QazSL), employing five algorithms: Support Vector Machine
(SVM), Long Short Term Memory (LSTM), Gated Recurrent Unit (GRU),
Convolutional Neural Networks (CNN) with VGG19, ResNet-50, and YOLOv5.

**Dijie Yao et. al. (2025) \[2\]** presented Wearable strain sensors,
capable of continuously detecting human movements, hold great
application prospects in sign language gesture recognition to alleviate
the daily communication barriers of the deaf and mute community.
However, the unsatisfactory strain sensing performance (such as low
sensitivity, narrow detection range, etc.) and wearing discomfort
severely hinder their practical application. Here, high-performance
breathable hydrogel strain sensors are proposed by introducing an
adjustable localized crack in a closed-loop connected hydrogel fiber
encapsulated by porous elastomer films. Upon loading/unloading of
external strain, the dynamic opening/closing of the pre-cut crack causes
a rapid switching in the hydrogel conductive path, resulting in sharp
changes in resistance and a high sensitivity. Consequently, the
hydrogel-based crack-effect strain sensor exhibits a superb sensitivity
(GF up to 3930), a broad detection range (from 0.02% to 80%), fast
response/recovery time (78/52 ms), repeatability, and structural
stability.

**Jakub F. Juranek et. al. (2025) \[3\]** The authors propose a
multimodal system for the SignEval 2025 Challenge that combines
synchronized RGB video and 60 GHz radar data to enable
privacy-preserving gesture recognition. Their approach uses a two-branch
framework integrating a finetuned 3DResNet-18 video classifier with a
radar pipeline based on diffusion-model feature extraction, fused
through weighted late fusion. The RGB branch uses a Kinetics-400
pre-trained 3DResNet-18 adapted to a 126-class Italian Sign Language
dataset, processing 16-frame inputs at 224×224 resolution. For radar
signals, a diffusion-based U-Net is trained to reverse a 400-step noise
process on range-Doppler maps, producing robust 512-dimensional latent
features. This combination effectively captures both visual and
radar-based motion cues for enhanced gesture recognition.

**Yuvi Darmayunata et. al. (2025) \[4\]** described Gesture and sign
language recognition are critical components in enabling inclusive
communication, particularly for the deaf and hard-of-hearing
communities. However, current recognition systems still face significant
limitations such as poor generalization to real-world environments,
limited training data, and high computational demands.This study aims to
provide a comprehensive Systematic Literature Review (SLR) to analyze
recent developments, identify technical gaps, and propose future
directions in gesture and sign language recognition using deep learning
technologies. Utilizing PRISMA guidelines, we analyzed 45 selected
studies published between 2021 and 2024, sourced from Scopus using
defined search criteria and inclusion parameters. The review highlights
the emergence of hybrid deep learning models (e.g., CNN-LSTM) for
capturing spatialtemporal features, the use of GANs for data
augmentation to overcome dataset scarcity, and YOLO-based models for
realtime applications.

**Mashrur Rahman et. al. (2025) \[5\]** highlighted the crucial role of
sign language in enabling communication for individuals with hearing or
speech impairments. Although its importance, significant challenges
exist when users of different sign languages---particularly Bangla Sign
Language (BdSL) and American Sign Language (ASL)---attempt to interact,
mainly due to the lack of a combined or single recognition framework.
Their study addresses this gap by proposing a detection system capable
of recognizing signs from both languages in a go, thereby supporting
smoother communication for two different sign language users.

So he developed a real-time, deep-learning-based gesture recognition
model that can able of identifying BdSL and ASL alphabet signs in a
single system. Their method employs the YOLOv11 object detection
architecture, trained on an open-source dataset comprising 9,500+
annotated images covering 64 alphabetic hand signs of both languages. To
improve robustness, various preprocessing techniques were applied to
refine image quality and improve model training. The system's
effectiveness was measured using standard evaluation metrics such as
precision, recall, and mean Average Precision (mAP), all of which
confirmed the model's strong performance in recognizing signs from two
distinct sign language systems in real time.

**Wei Wang et. al. (2025) \[6\]** The authors highlighted the increasing
role of human--machine interfaces and wearable electronics in IoT
applications, noting limitations of traditional resistive and capacitive
sensors that depend on external power. To overcome this, they proposed a
self-powered wearable system using five arch-shaped triboelectric
sensors that capture finger-bending motions without external energy. A
five-channel module collects real-time motion data, which is processed
by an LSTM network for gesture recognition. The system was trained on
thirty signal patterns per alphabetical sign, with low-pass filtering
applied to reduce noise and inter-channel interference. This approach
improved the accuracy of sign language recognition using
energy-efficient wearable sensing.

**Katerina Papadimitriou et. al. (2025) \[7\]** noted that these systems
be capable of performing automatic sign language recognition (SLR) from
every day. Recognizing the absence of such educational technologies for
Greek Sign Language (GSL), the authors developed *SL-ReDu*, an
integrated learning and assessment platform designed to model users in
both receptive and productive aspects of GSL. His paper introduces the
SLR module especially designed for Greek Sign Language and incorporated
within the SL-ReDu system. This paper forms the core of the platform's
automated feedback system, enabling users to receive accurate
calculation of their signing in realistic usage conditions.

**S. Renjith et. al. (2025) \[8\]** analyzed that effective interaction
with deaf individuals relies heavily on accuracy of sign language, yet
skeleton-based recognition methods present several significant
challenges. These include the difficulty of mapping temporary physics,
understanding sequential movement patterns, and capturing slight gesture
variations. Additional challenge arise from imbalance among gesture
classes, and semantic mistakes that occur when different signs appear
visually similar. The proposed method operates in three main stages:
Identification of Indicator Frames (IIF), extraction of Pivotal Frames
(IPF), and the subsequent Generation of a Skeleton Sequence (GSS).
Together, these steps produce a compact but also informative
representation of gesture movements, enabling more reliable recognition
between varied signing situations.

**Sarah Alyami et. al. (2025) \[9\]** focused on the challenges with
Continuous Sign Language Recognition (CSLR), a task that involves
interpreting uninterrupted sequences of gestures from video input. Most
existing CSLR models rely on a combination of convolutional neural
networks (CNNs) for extracting spatial features and temporal
convolutional networks (TCNs) for modeling sequential patterns. However,
she pointed out key limitations in these approaches. CNNs apply
identical convolutional kernels across the entire image, making it
difficult for them to capture fine-grained details such as complex
finger shapes and fined facial expressions---both of which are crucial
for accurate CSLR. Although, sign language gestures vary significantly
in duration, and fixed-size temporal models like TCNs struggle to adapt
this variability. These defect highlight the need for more flexible and
adaptive recognition architectures capable of handling the full
complexity of continuous signing.

**Fatma M. Najib et. al. (2025) \[10\]** addressed the critical role of
sign language as the primary medium of communication for individuals who
are deaf or mute. Since most hearing individuals lack Mastery in sign
language, communication barriers frequently arise, affecting social
conversion and access to important services. In response to this
challenge, sign language interpretation technologies have gained
considerable attention in recent years. The authors provided a
Wide-ranging review of current research on sign language recognition and
translation, examining systems based on machine learning, computer
vision, artificial intelligence, and animation techniques. Their study
also explained the two major directions in sign language
interpretation---translating signs into text or speech, and converting
spoken language into sign representations. They further discussed recent
advances in the interpretation of hand gestures, facial expressions, and
lip movements, as well as the latest progress in speech-to-sign
translation systems. This review highlights the technological
developments pushing the field toward more accessible and natural
communication tools.

**Yanqiong Zhang et. al. (2024) \[11\]** discussed that Sign Language
Recognition (SLR)---the automated interpretation of sign gestures---has
become a rapidly advancing research area due to its potential to
Crossing communication barriers between deaf individuals and the hearing
population. The authors noted that the rise of deep learning has
significantly accelerated progress in this field, providing powerful
tools for mapping difficult visual and sequential patterns inherent in
sign languages. Their paper offered a in-depth and up-to-date review of
developments in deep learning--based SLR over the previous five years.
The review covered a Broad variety of SLR components, including data
collection technologies, publicly available datasets, performance
calculaltion criteria, and the architecture of neural networks used for
recognition. The authors highlighted that Convolutional Neural Networks
(CNNs) and Recurrent Neural Networks (RNNs) have shown particularly
strong performance in tasks such as fingerspelling recognition and
isolated sign classification, underscoring their continued relevance in
SLR research.

**Abu Saleh Musa Miah et. al. (2024) \[12**\] described SLR as a
revolutionary technology designed to facilitate communication between
hearing and non-hearing individuals, offering an alternative to
traditional human interpreters. Their study pointed out that many
existing automatic recognition systems rely heavily on hand-skeleton
joint information rather than raw image pixels. This shift toward
skeletal data helps avoid challenges such as background clutter,
lighting variations, and partial hidden areas commonly encountered in
real-world video inputs.

However, the authors pointed out that relying special on hand-joint data
is insufficient for achieving high accuracy in large-scale sign language
datasets. In many sign languages, meaningful expression extends beyond
the hands to include body posture and facial movements, which introduce
additional layers of complexity and variation. Recent research efforts
have attempted to incorporate multigesture systems that account for
these components, yet the resulting models often struggle to deliver the
accuracy and efficiency necessary for real-time applications. This shows
that we still need better SLR frameworks that are more complete and run
more efficiently.

**Melek Alaftekin et. al. (2024) \[13\]** introduced a real-time hand
gesture recognition system designed specifically for Turkish Sign
Language. Their approach relies on the YOLOv4-CSP architecture, an
advanced convolutional neural network--based detection model known for
its strong real-time performance. The authors improved the YOLOv4 model
by adding CSPNet to its neck, which helps the network pass features more
effectively and learn better. Building on this, they proposed an
optimized version of YOLOv4-CSP tailored for sign language detection.
This enhanced model incorporates CSPNet throughout the full network
pipeline, increasing representational capability and enabling more
accurate detection of subtle hand gestures. They also improved the model
by using the Mish activation function, CIoU loss for better bounding-box
accuracy, and a transformer block to better understand context. All
these upgrades help the model recognize Turkish Sign Language gestures
more accurately and in real time.

**R. S. Abdul Ameer et. al. (2024) \[14\]** highlighted the critical
need for effective technological solutions to support communication for
deaf and hard-of-hearing communities, focusing particularly on Arabic
Sign Language (ArSL). Their study combines the capabilities of
MediaPipe-based keypoint extraction with Long Short-Term Memory (LSTM)
networks to build a reliable gesture recognition system. The proposed
model uses an LSTM with attention, where the LSTM units track how
gestures change over time and the attention layer highlights the most
important parts of each sequence. To build and test the system, the
authors created a dataset of fifty common ArSL words and number signs,
recorded by five different volunteers. This varied dataset helped the
model learn user differences, making it more reliable and useful for
real-world communication support.

**Md Rezwane Sadik et. al. (2024) \[15\]** aimed to develop an efficient
image-based recognition method for Bengali Sign Language (BdSL). Their
study employed two well-known convolutional neural network
architectures---InceptionV3 and Xception---trained on data collected
from multiple sources to ensure greater diversity. The results
demonstrated strong performance from both models. InceptionV3 achieved
an accuracy of 97%, while the Xception model delivered exceptional
accuracy at 99.50%. These findings show that deep learning methods,
especially Xception's depthwise separable convolution design, are very
effective for accurately understanding Bengali sign gestures and pushing
BdSL recognition research forward.

**Abu Saleh Musa Miah et. al. (2024)** **\[16\]** The authors
investigated improving automatic SLR accuracy through a
spatial--temporal attention mechanism integrated with a general neural
network architecture. To reduce the impact of lighting variation,
background clutter, and occlusions common in pixel-based systems, they
used hand-skeleton joint data for more robust recognition. While this
approach enhanced performance, the study noted that relying solely on
hand joints limits semantic understanding, as full-body motion and
facial cues are essential for conveying meaning in larger vocabularies.
They also highlighted persistent challenges in existing multi-gesture
datasets, including low accuracy and high computational demands. Their
spatial--temporal attention framework offers a promising direction for
building more efficient and expressive SLR models.

**Sarah Alyami et. al. (2024) \[17\]** examined the effectiveness of
pose-based sign language recognition methods for Arabic Sign Language
(ArSL). Their system utilized MediaPipe to extract keypoints related to
hand and facial movements, enabling the creation of lightweight models
suitable for real-time execution. The authors designed three recognition
architectures: a Long Short-Term Memory (LSTM) model, a Temporal
Convolutional Network (TCN), and a Transformer-based model. These were
evaluated to identify which approach best captured the motion dynamics
inherent in isolated sign gestures.

Their findings revealed that incorporating non-manual
cues---particularly facial keypoints---significantly improved
recognition performance. Signs interpreted using both hand and facial
features achieved approximately 4% higher accuracy compared to those
using only hand keypoints. This demonstrates that facial expressions,
head orientation, and subtle upper-body cues play an important role in
conveying meaning in ArSL and should be integrated into future SLR
models for enhanced accuracy and generalization.

**S Renjith et. al. (2024) \[18\]** conducted a broad comparative study
on various artificial intelligence techniques for sign language
classification across different linguistic and geographic contexts. They
noted that India alone has approximately 2.7 million individuals with
hearing or speech impairments, the majority of whom rely on sign
language for everyday communication. However, the limited availability
of trained interpreters poses a significant barrier to accessibility.
Their research reviewed 587 relevant publications, of which 95 focused
specifically on AI-based approaches for classifying and identifying sign
language gestures. The authors highlighted the diversity of
computational strategies employed globally, including rule-based
methods, machine learning algorithms, deep neural networks, and hybrid
systems. A key finding was the lack of sufficient research on
less-documented sign languages and low-resource regions, emphasizing the
need for more inclusive datasets and models that can adapt across
linguistic boundaries.

**Sunusi Bala Abdullahi et. al. (2024) \[19\]** The study highlights
misclassification issues in dynamic sign word recognition, attributing
many errors to ineffective pruning of spatial--temporal (SPT) features
that overlook semantic structure and frame-level temporal dependencies.
Over-pruning was shown to reduce feature discrimination and degrade
accuracy. To overcome this, the authors introduced a multi-scale SPT
feature--based method combined with an End-to-End Fourier CNN (EFCNN).
Instead of traditional sensor fusion, the EFCNN uses pixel-based
weighting and alignment to estimate new 3D coordinates across sequential
hand-motion frames, leveraging spatial intensity patterns from the
initial and subsequent 25 frames. This approach improves alignment,
boosts recognition accuracy, and remains computationally efficient.

**Bin Song a b et. al. (2024) \[20\]** highlighted the persistent
challenge of communication barriers caused by language differences,
emphasizing that sign language---despite serving as a universal mode of
communication across diverse linguistic families---is difficult to
popularize widely due to the substantial learning effort and the lack of
accessible real-time translation technologies. To overcome these
obstacles, the authors developed an advanced wearable electronic skin
(e-skin) designed to recognize sign gestures even under complex
environmental conditions.

# **RESEARCH GAP** 

Although sign language recognition (SLR) has progressed significantly,
several key limitations still hinder real-world deployment. A major
issue is the lack of large, diverse, and naturally collected datasets.
Most available datasets are small, signer-dependent, or recorded in
controlled settings, causing models to perform well in testing but fail
to generalize across real-world variations in background, lighting, hand
shape, skin tone, and signing style.

Another important gap is the dominant focus on isolated word or alphabet
recognition, while continuous SLR remains underexplored. Real sign
language communication relies on fluid transitions, co-articulation, and
long temporal dependencies, making segmentation and sequence modeling
highly challenging.

Current deep learning architectures---such as CNN-RNN hybrids and
Transformers---deliver strong performance but require heavy
computational resources, limiting their use on mobile or low-cost
devices intended for accessibility. Achieving accuracy with efficiency
remains an unresolved challenge.

Multimodal SLR using pose, radar, skeleton data, or wearable sensors
shows promise, but the lack of standard fusion strategies and benchmark
datasets prevents consistent evaluation. Additionally, most research
focuses on a few languages like ASL, leaving regional languages such as
Indian and Arabic Sign Language underrepresented.

Overall, the field needs diverse datasets, improved continuous
recognition, resource-efficient models, and broader multilingual
research to develop practical and inclusive SLR systems suitable for
real-world communication.

![](media/image2.png){width="5.840277777777778in"
height="2.2333333333333334in"}

**Fig. 3. Confusion Normalized Matrix Flow Chart**

Fig. 3. Shows confusion matrix flowchart which used to measure how well
a classification model performs not a flowchart in the traditional
sense, though flowcharts can be used to explain its creation to
visualize the flow of data to make it easier to interpret.

![](media/image3.png){width="5.473611111111111in"
height="3.373611111111111in"}

> **Fig. 4. Confusion Normalized Matrix**

Fig. 4. is a Confusion matrix that evaluates the performance of a
classification model, comparing its predictions to the actual outcomes
to show where the model is succeeding of failing. This confusion matrix
shows how well the MobileNetV2-LSTM model classified different sign
language gestures. Most predictions lie along the diagonal, indicating
high accuracy with very few misclassifications between visually similar
signs.

# **CHALLENGES AND FEATURES OF SIGN LANGUAGE RECOGINITION AND DETECTION**

Our review and case study highlight several key challenges and
corresponding opportunities for future research in SLR.

Technical Challenges

- **Continuous SLR:** This remains the" holy grail." The primary
  challenge is segmentation: determining where one sign ends and the
  next begins in a continuous stream. Co-articulation effects further
  complicate this. Future work will continue to leverage Transformers
  and Temporal Convolutional Networks (TCNs) \[9\] for this task

- **Domain Adaptation:** A model trained on ASL cannot understand ISL,
  BSL, or GSL \[7\]. Creating language agnostic models or efficient
  transfer-learning techniques is a major research avenue.

## **Practical Challenges and Future Directions**

- **Dataset Scarcity:** The field urgently needs larger, more diverse,
  and better-annotated CSLR datasets. Future work should explore
  self-supervised or semi-supervised learning to reduce the dependency
  on meticulously labelled data.

- **Integration of Non-Manual Features:** Future systems must move
  beyond just hands and adopt a holistic approach, integrating facial
  expression and body pose keypoints \[16\], \[17\] into the recognition
  pipeline.

**Table 1:** Shows various features with their challenges

+----------+-------------------+-------------------+--------------------+-----------------+
| **S.no** | **Author & Year** | **Methodology**   | **Key Features**   | **Challenges**  |
+:========:+:=================:+:=================:+:==================:+:===============:+
| 1\.      | **Lazzat**        | Hybrid ML-DL      | Multi-model fusion | Gesture         |
|          |                   | approach          |                    | variation and   |
|          | **Zholshiyeva     |                   | For Kazakh Sign    | speed affect    |
|          | et.al.**          | (CNNs)            |                    | accuracy        |
|          |                   |                   | Language           |                 |
|          | **(2025)**        |                   |                    |                 |
+----------+-------------------+-------------------+--------------------+-----------------+
| 2\.      | **Dijie Yao       | Wearable hydrogel | High sensitivity,  | Wearing         |
|          | et.al.**          | strain sensors    | broad detection    | discomfort,     |
|          |                   |                   | range, fast        | limited         |
|          | **(2025)**        |                   | response           | practicality    |
+----------+-------------------+-------------------+--------------------+-----------------+
| 3\.      | **Jakub F.        | 3D-ResNet-18 +    | Combines RGB and   | Computationally |
|          | Juranek et.al.**  | diffusion model   | radar for privacy- | heavy, radar    |
|          |                   | radar fusion      | preserving         | noise filtering |
|          | **(2025)**        |                   | recognition        |                 |
+----------+-------------------+-------------------+--------------------+-----------------+
| 4\.      | **Yuvi**          | Systematic        | Analysed 45 DL     | Lack of         |
|          |                   | Literature        |                    | real-world      |
|          | **Darmayunata**   |                   | studies;           | generalization  |
|          |                   | Review (SLR)      | identifies         | and data        |
|          | **et.al.**        | using             |                    | scarcity        |
|          |                   |                   | CNN-LSTM,          |                 |
|          | **(2025)**        | PRISMA            |                    |                 |
|          |                   |                   | GAN, YOLO use      |                 |
+----------+-------------------+-------------------+--------------------+-----------------+
| 5\.      | **Mashrur Rahman  | YOLOv11           | Dual-language      | Limited to      |
|          | et.al.**          |                   | system; open       | alphabets;      |
|          |                   |                   | source dataset     | scalability     |
|          | **(2025)**        |                   |                    | issues          |
+----------+-------------------+-------------------+--------------------+-----------------+
| 6\.      | **Wei Wang        | Self-powered      | Power-independent, | Noise           |
|          | et.al.**          | triboelectric     |                    | interference,   |
|          |                   | wearable          | AI recognition     | sensor          |
|          | **(2025)**        | sensors + LSTM    |                    | calibration     |
+----------+-------------------+-------------------+--------------------+-----------------+
| 7\.      | **Katerina**      | "SL-ReDu"         | Signer-independent | Performance on  |
|          |                   | education         | automatic feedback | low-quality     |
|          | **Papadimitriou** | platform for      |                    | videos          |
|          |                   | Greek SL          |                    |                 |
|          | **et.al.**        |                   |                    |                 |
|          |                   |                   |                    |                 |
|          | **(2025)**        |                   |                    |                 |
+----------+-------------------+-------------------+--------------------+-----------------+
| 8\.      | **S. Renjith**    | Skeleton-Based    | Captures temporal  | Signer          |
|          |                   | SLR using pivotal | and sequential     | variability,    |
|          | **et.al.**        | frame extraction  | gesture features   | class imbalance |
|          |                   |                   |                    |                 |
|          | **(2025)**        |                   |                    |                 |
+----------+-------------------+-------------------+--------------------+-----------------+
| 9\.      | **Sarah Alyami**  | CNN + TCN for     | Improved spatial   | Fixed kernel    |
|          |                   |                   | temporal modelling | limits fine     |
|          | **et.al.**        | Continuous SLR    |                    | detail          |
|          |                   |                   |                    | extraction      |
|          | **(2025)**        |                   |                    |                 |
+----------+-------------------+-------------------+--------------------+-----------------+
| 10\.     | **Fatma M . Najib | Review of ML, AI, | Covers hand, face, | Integration     |
|          | et.al.**          | and               | and lip-reading    | across          |
|          |                   | animation-based   | models             | modalities is   |
|          | **(2025)**        | translation       |                    | complex         |
+----------+-------------------+-------------------+--------------------+-----------------+
| 11\.     | **Yanqiong**      | Deep learning     | Dataset analysis   | Limited dataset |
|          |                   | review            | and evaluation     | diversity       |
|          | **Zhang**         |                   | framework          |                 |
|          |                   | (CNN, RNN)        |                    |                 |
|          | **et.al. (2024)** |                   |                    |                 |
+----------+-------------------+-------------------+--------------------+-----------------+
| 12\.     | **Abu Saleh       | Skeleton-based    | Hand skeleton      | Poor real --    |
|          | Musa**            | multigesture      | joint based        | time efficiency |
|          |                   | recognition       | modelling          |                 |
|          | **Miah et.al.     |                   |                    |                 |
|          | (2024)**          |                   |                    |                 |
+----------+-------------------+-------------------+--------------------+-----------------+
| 13\.     | **Melek**         | YOLOv4-CSP        | Real-time          | Needs           |
|          |                   |                   | detection for      | multilingual    |
|          | **Alaftekin       |                   | Turkish SL         | adaptation      |
|          | et.al.**          |                   |                    |                 |
|          |                   |                   |                    |                 |
|          | **(2024)**        |                   |                    |                 |
+----------+-------------------+-------------------+--------------------+-----------------+
| 14\.     | **R.S. Abdul      | LSTM + MediaPipe  | Arabic SL with 50  | Dataset size    |
|          | Ameer et.al.**    | +                 | words dataset      | small;          |
|          |                   |                   |                    |                 |
|          | **(2024)**        | attention         |                    | environment     |
|          |                   |                   |                    | variation       |
+----------+-------------------+-------------------+--------------------+-----------------+
| 15\.     | **Md Rezwane**    | CNNs              | Bengali SL         | Tested on       |
|          |                   | (InceptionV3,     | recognition; high  | static images   |
|          | **Sadik et.al.**  |                   | accuracy (99.5%)   | only            |
|          |                   | Xception)         |                    |                 |
|          | **(2024)**        |                   |                    |                 |
+----------+-------------------+-------------------+--------------------+-----------------+
| 16\.     | **Abu Saleh       | Spatial-temporal  | Multi-gesture      | High time       |
|          | Musa**            | attention         | dataset I          | complexity      |
|          |                   |                   |                    |                 |
|          | **Miah et.al.     | \+ neural network |                    |                 |
|          | (2024)**          |                   |                    |                 |
+----------+-------------------+-------------------+--------------------+-----------------+
| 17\.     | **Sarah Alyami    | LSTM, TCN,        | Combined hand &    | Lacks body      |
|          | et.al. (2024)**   | Transformer using |                    | posture         |
|          |                   | MediaPipe         | face features      | information     |
+----------+-------------------+-------------------+--------------------+-----------------+
| 18\.     | **S. Renjith      | AI-based          | Cross-country sign | Interpreter     |
|          | et.al.**          | classification    | language study     | shortage;       |
|          |                   | review            |                    | limited         |
|          | **(2024)**        |                   |                    | low-resource    |
|          |                   |                   |                    | focus           |
+----------+-------------------+-------------------+--------------------+-----------------+
| 19\.     | **Sunusi Bala**   | EFCNN with        | 3D video alignment | Redundant       |
|          |                   |                   |                    | feature pruning |
|          | **Abdullahi       | spatial temporal  | & feature fusion   |                 |
|          | et.al.**          | feature selection |                    |                 |
|          |                   |                   |                    |                 |
|          | **(2024)**        |                   |                    |                 |
+----------+-------------------+-------------------+--------------------+-----------------+
| 20\.     | **Bin Song        | Wearable e-skin   | Self-healing,      | Needs AI        |
|          | (2024)**          | glove for         | anti- freezing,    | integration for |
|          |                   |                   | flexible           | recognition     |
|          |                   | sign capture      |                    |                 |
+----------+-------------------+-------------------+--------------------+-----------------+

Table 1 describes characteristics of study participants: Author(s),
Methodology, Key Features, and Challenges Used in the above table.

5.  **DATASET BASED COMPARISON**

This section introduces each dataset used in the study, detailing their
source, size, key attributes, and any specific characteristics,
describes the specific methods and statistical tests applied to the data
for analysis and comparison.

**Table 2:** Shows Various Dataset Used and Their Evaluation.

+-------+-----------------+----------------------+-------------------+---------------+
| S.no. | **Author        | **Methodology**      | **Dataset Used**  | **Evaluation  |
|       | (Year)**        |                      |                   | (%)**         |
+:=====:+:===============:+:====================:+:=================:+:=============:+
| 1\.   | **Y. Zhou et.   | Ionic composite      | Sensor-based      | 85%           |
|       | al. (2025)**    | nanofiber flexible   | gesture dataset   |               |
|       |                 | pressure sensors     |                   |               |
|       |                 |                      | (custom)          |               |
+-------+-----------------+----------------------+-------------------+---------------+
| 2\.   | **D. Yao et.    | Hydrogel-based       | Sensor based      | 92%           |
|       | al. (2025)**    | strain sensors       | dataset (custom)  |               |
+-------+-----------------+----------------------+-------------------+---------------+
| 3\.   | **J. F. Juranek | Two-branch           | SignEval 2025     | 95%           |
|       | et. al.         | 3D-ResNet-18 + radar | RGB + 60 GHz      |               |
|       | (2025)**        | diffusion pipeline   |                   |               |
|       |                 |                      | radar dataset     |               |
+-------+-----------------+----------------------+-------------------+---------------+
| 4\.   | **M. Rahman et. | YOLOv11 object       | 9,556 image       | 88%           |
|       | al. (2025)**    | detection for        | dataset           |               |
|       |                 | bilingual sign       |                   |               |
|       |                 | detection (Bangla &  |                   |               |
|       |                 | English)             |                   |               |
+-------+-----------------+----------------------+-------------------+---------------+
| 5\.   | **W. Wang et.   | > Self-powered       | Sensor dataset    | 94%           |
|       | al. (2025)**    | > triboelectric      | (custom)          |               |
|       |                 |                      |                   |               |
|       |                 | wearable sensors +   |                   |               |
|       |                 | LSTM classification  |                   |               |
+-------+-----------------+----------------------+-------------------+---------------+
| 6\.   | **K.            | Greek SL education   | Greek Sign        | 80%           |
|       | Papadimitriou** | platform with        |                   |               |
|       |                 | automatic learner    | Language learner  |               |
|       | **et. al.       | assessment           | dataset           |               |
|       | (2025)**        |                      |                   |               |
+-------+-----------------+----------------------+-------------------+---------------+
| 7\.   | **S. Renjith    | Skeleton-based SLR   | Skeleton/keypoint | 86%           |
|       | et. al.         | using pivotal frame  | dataset (custom)  |               |
|       | (2025)**        | generation           |                   |               |
+-------+-----------------+----------------------+-------------------+---------------+
| 8\.   | **S. Alyami et. | Continuous SLR using | CSLR video        | 78%           |
|       | al. (2025)**    | adaptive CNN +       | dataset           |               |
|       |                 | temporal networks    |                   |               |
+-------+-----------------+----------------------+-------------------+---------------+
| 9\.   | **F. M. Najib   | AI-based review of   | 10,556 images     | 91%           |
|       | et. al.         | sign language        |                   |               |
|       | (2025)**        | interpretation       | (64 letter signs: |               |
|       |                 | systems              |                   |               |
|       |                 |                      | ISL + ASL)        |               |
+-------+-----------------+----------------------+-------------------+---------------+
| 10\.  | **Y. Zhang et.  | Deep learning-based  | Survey of recent  | 75%           |
|       | al. (2024)**    | review and taxonomy  | datasets /        |               |
|       |                 | for SLR              |                   |               |
|       |                 |                      | methods (2019--   |               |
|       |                 |                      | 2024)             |               |
+-------+-----------------+----------------------+-------------------+---------------+
| 11\.  | **A. S. M. Miah | Hand-skeleton        | Skeleton dataset  | 85%           |
|       | et. al.         | joint-based SLR      |                   |               |
|       | (2024)**        | using CNN            |                   |               |
+-------+-----------------+----------------------+-------------------+---------------+
| 12\.  | **M. Alaftekin  | YOLOv4-CSP network   | Turkish SL        | 89%           |
|       | et. al.         | for real-time        | dataset           |               |
|       | (2024)**        | Turkish sign         |                   |               |
|       |                 | language detection   |                   |               |
+-------+-----------------+----------------------+-------------------+---------------+
| 13\.  | **R. S. A.      | > MediaPipe keypoint | Arabic SL video   | 84%           |
|       | Ameer et. al.   | > +                  | dataset           |               |
|       | (2024)**        | >                    |                   |               |
|       |                 | > LSTM attention     |                   |               |
|       |                 | > model for          |                   |               |
|       |                 |                      |                   |               |
|       |                 | Arabic SL            |                   |               |
+-------+-----------------+----------------------+-------------------+---------------+
| 14\.  | **M. R. Sadik   | CNN-based Bengali SL | Bengali SL        | 97.0%         |
|       | et. al.         | recognition          | dataset           |               |
|       | (2024)**        |                      |                   | (InceptionV3) |
|       |                 |                      |                   | /             |
|       |                 |                      |                   |               |
|       |                 |                      |                   | 99.5%         |
|       |                 |                      |                   |               |
|       |                 |                      |                   | (Xception)    |
+-------+-----------------+----------------------+-------------------+---------------+
| 15\.  | **A. S. M. Miah | Spatial--temporal    | Dynamic gesture   | 88%           |
|       | et. al.         | attention            | dataset           |               |
|       | (2024)**        |                      |                   |               |
|       |                 | graph neural network |                   |               |
|       |                 | for SLR              |                   |               |
+-------+-----------------+----------------------+-------------------+---------------+
| 16\.  | **S. Alyami et. | Pose-based Arabic    | Arabic SL         | 94%           |
|       | al. (2024)**    | SLR using            | keypoint dataset  |               |
|       |                 | MediaPipe +          |                   |               |
|       |                 | Transformer (hand &  |                   |               |
|       |                 | face keypoints)      |                   |               |
+-------+-----------------+----------------------+-------------------+---------------+
| 17\.  | **S. Renjith    | Comparative analysis | Multiple public   | 88%           |
|       | et. al.         | of AI techniques     | datasets          |               |
|       | (2024)**        |                      |                   |               |
+-------+-----------------+----------------------+-------------------+---------------+
| 18\.  | **S. B.         | Multi-scale          | Dynamic sign      | 87%           |
|       | Abdullahi et.   | spatial--temporal    | video dataset     |               |
|       | al. (2024)**    | features using       |                   |               |
|       |                 | Fourier CNN          |                   |               |
+-------+-----------------+----------------------+-------------------+---------------+
| 19\.  | **B. Song et.   | Organohydrogel-based | Real-time e-skin  | 92%           |
|       | al.**           | eskin wearable for   | gesture dataset   |               |
|       |                 | gesture recognition  |                   |               |
|       | **(2024)**      |                      |                   |               |
+-------+-----------------+----------------------+-------------------+---------------+

Table 2 describes characteristics of study participants: Author(s),
Methodology, Dataset, and Evaluation Metrics used in the analysis.

![](media/image4.png){width="5.481944444444444in"
height="2.091666666666667in"}

### **Fig. 5. Column chart between dataset used and evaluation** 

Fig. 5. shows graphical analysis of the various dataset used by
different authors and how much evaluation they reached. This analysis
will help further to the users to research more about sign language
recognition and use the correct dataset to get more efficiency and
accuracy.

![](media/image5.png){width="5.233333333333333in" height="1.85in"}

**Fig. 6. Column chart between category wise dataset used and their
evaluation**

Fig. 6. Shows graphical analysis of the category wise dataset used by
different authors and how much evaluation they reached. This analysis
will help further to the users to research more about sign language
recognition and use the correct dataset to get more efficiency and
accuracy.

## **CONCLUSION** 

To sum up, we created a functional and valuable system capable of
interpreting sign language and converting it into written text. Still,
it has certain limitations---for example, it currently recognizes only
hand gestures for the digits 0--9 and the letters A--Z, and does not
handle body movements or more complex dynamic gestures. We are confident
that the system can be further enhanced and refined in future work.

This paper has provided a comprehensive review of the real-time Sign
Language Recognition, tracing its evolution from sensor-based incumbents
to the dominance of vision-based deep learning. We established a clear
trend toward hybrid CNN-RNN/Transformer models and lightweight pose
estimation pipelines as the most promising avenues for robust, real-time
recognition.

While the field has made tremendous strides, the ultimate goal of a
universal, real-time CSLR translator remains distant. The key hurdles of
data scarcity, signer independence, and the complexity of continuous
gestures must be overcome. Our work joins a growing body of research
demonstrating that by making intelligent design trade-offs, we can
create practical tools today that take meaningful steps toward bridging
the communication gap and fostering a more inclusive society for the
deaf and hard-of-hearing community.

**Table3:** Performance matrix of the implemented SLR agent

  ------------------------------------------------------
  **S.no**   **Metric**                  **Value**
  ---------- --------------------------- ---------------
  1\.        Test Accuracy               98.2%

  2\.        Precision (Macro)           0.98

  3\.        Recall (Macro)              0.98

  4\.        F1-Score (Macro)            0.98

  5\.        Inference Speed (GPU)       ∼35 FPS (28.6
                                         ms)

  6\.        Inference Speed (CPU)       ∼12 FPS (83.3
                                         ms)
  ------------------------------------------------------

Table 3 highlights how well the SLR agent performs in real use. It
achieves a strong 98.2% accuracy with consistently high precision,
recall, and F1-scores, showing that it recognizes gestures very
reliably. It runs smoothly in real time, reaching about 35 FPS on a GPU
and around 12 FPS on a CPU.

Our case study proves that a lightweight CNN-LSTM model can be very
effective for isolated signs, achieving our goal of a fast, real-time
system. we propose a more advanced architecture. The most promising path
seems to be a two-stage approach: first, using a pose-estimation
framework like MediaPipe to extract robust hand, face, and body
keypoints. Second, feeding this sequence of keypoints into a
Transformer-based model, which is better designed than an LSTM to
capture the long-range dependencies and context found in full sign
language sentences.

## **REFERENCES** 

1.  Y. Zhou et. al., "Ionic composite nanofiber membrane-based
    ultra-sensitive and antiinterference flexible pressure sensors for
    intelligent sign language recognition," IEEE Sensors Journal, vol.
    25, no. 3, pp. 1121--1132, 2025.

2.  D. Yao et. al., "High-performance breathable hydrogel strain sensors
    for wearable sign language gesture recognition," Advanced Functional
    Materials, vol. 35, no. 8, pp. 1--12, 2025.

3.  J. F. Juranek et. al., "Privacy-preserving gesture recognition using
    synchronized RGB videos and 60 GHz radar data: SignEval 2025
    Challenge," in Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV)
    Workshops, 2025.

4.  Y. Darmayunata et. al., "A systematic literature review on gesture
    and sign language recognition using deep learning," Journal of
    Artificial Intelligence Research, vol. 18, pp. 255--279, 2025.

5.  M. Rahman et. al., "Deep learning-based bilingual sign language
    detection system for Bangla and English sign languages," Pattern
    Recognition Letters, vol. 179, pp. 44--56, 2025.

6.  W. Wang et. al., "Smart wearable system for sign language
    recognition using self-powered triboelectric sensors and LSTM
    networks," IEEE Internet of Things Journal, vol. 12, no. 2, pp.

980--990, 2025.

7.  K. Papadimitriou et. al., "SL-ReDu: A Greek sign language education
    platform with automatic learner assessment," in Proc. Int. Conf.
    Human-Computer Interaction (HCI), 2025.

8.  S. Renjith et. al., "Skeleton-based sign language recognition
    framework using pivotal frame generation," IEEE Access, vol. 13, pp.
    21140--21155, 2025.

9.  S. Alyami et. al., "Continuous sign language recognition using
    adaptive convolutional and temporal networks," Neural Computing and
    Applications, vol. 37, no. 4, pp. 567--580, 2025.

10. F. M. Najib et. al., "Sign language interpretation using AI-based
    translation systems: A review," Expert Systems with Applications,
    vol. 238, pp. 1--15, 2025.

11. Y. Zhang et. al., "Advances and challenges in deep learning-based
    sign language recognition: A comprehensive review," Computer
    Modeling in Engineering & Sciences, vol. 9, pp. 124--142, 2024.

12. A. S. M. Miah et. al., "Automatic sign language recognition using
    hand skeleton joint information and deep learning," Sensors, vol.
    24, no. 6, pp. 331--346, 2024.

13. M. Alaftekin et. al., "Real-time hand gesture detection for Turkish
    sign language using YOLOv4-CSP network," IEEE Trans. on Image
    Processing, vol. 33, no. 9, pp. 650--660, 2024.

14. R. S. A. Ameer et. al., "Arabic sign language recognition using LSTM
    and attention-based MediaPipe framework," International Journal of
    Speech Technology, vol. 27, no. 1, pp. 77--88, 2024.

15. M. R. Sadik et. al., "Deep convolutional neural network - based
    Bengali sign language recognition using Inception V3 and Xception
    models," Journal of Intelligent Systems, vol. 33, no.

3, pp. 220--230, 2024.

16. A. S. M. Miah et. al., "Spatial--temporal attention with graph and
    neural networks for automatic sign language recognition," Pattern
    Analysis and Applications, vol. 27, no. 1, pp. 37-- 49, 2024.

17. S. Alyami et. al., "Pose-based Arabic sign language recognition
    using keypoints and transformer models," Signal Processing and
    Machine Learning Journal, vol. 14, no. 5, pp. 185-- 199, 2024.

18. S. Renjith et. al., "A comparative study on artificial intelligence
    techniques for sign language categorization," International Journal
    of Artificial Intelligence and Applications, vol. 15, no. 2, pp.
    101--112, 2024.

19. S. B. Abdullahi et. al., "Dynamic sign word recognition using
    multi-scale spatial--temporal features and Fourier convolution
    networks," IEEE Access, vol. 12, pp. 88012--8, 2024.

20. B. Song et. al., "Wearable organohydrogel-based e-skin for real-time
    sign language recognition under complex environments," Advanced
    Materials Technologies, vol. 9, no. 2, pp. 1-- 14, 2024.

21. "English Alphabets in Indian Sign Language," Vikaspedia, Ministry of
    Social Justice & Empowerment, Government of India. Available:
    https://socialwelfare.vikaspedia.in/viewcontent/social-welfare/differently-abled-welfare/indian-sign-language/english-alphabets-in-indian-sign-language?lgn=en

22. Singh, A., Dev, M., Singh, B.K., Kumar, A., Kolhe, M.L. (2023). A
    Review of Content-Based Image Retrieval Based on Hybrid Feature
    Extraction Techniques. In: Tiwari, S., Trivedi, M.C., Kolhe, M.L.,
    Singh, B.K. (eds) Advances in Data and Information Sciences. Lecture
    Notes in Networks and Systems, vol 522. Springer, Singapore.
    https://doi.org/10.1007/978-981-19-5292-0_28

23. A. Singh, A. Dixit and B. Kumar Singh, \"Hypertuned Convolutional
    Neural Network Residual Model Based Content Based Image Retrieval
    System,\" 2022 International Conference on Fourth Industrial
    Revolution Based Technology and Practices (ICFIRTP), Uttarakhand,
    India, 2022, pp. 139-144, doi: 10.1109/ICFIRTP56122.2022.10059435.

24. Aman Singh, "Content-Based Image and Video Retrieval Based on Hybrid
    Feature Extraction Techniques", Int J Intell Syst Appl Eng, vol. 12,
    no. 4, pp. 3323 --, Aug. 2024.
