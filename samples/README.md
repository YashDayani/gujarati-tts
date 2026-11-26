# Samples

## `model/`: the trained model

All nine files read the same text in each style at three liveliness (`pitch_range`) settings:

> નમસ્તે! હું ગુજરાતી બોલું છું. આજે હવામાન ખૂબ સરસ છે, ચાલો ફરવા જઈએ? મને તો ખૂબ મજા આવશે!

| Style | As trained (1.0) | Livelier (1.2) | Most lively (1.3) |
|---|---|---|---|
| Neutral | [NEUTRAL-pitch1.0.wav](model/NEUTRAL-pitch1.0.wav) | [NEUTRAL-pitch1.2.wav](model/NEUTRAL-pitch1.2.wav) | [NEUTRAL-pitch1.3.wav](model/NEUTRAL-pitch1.3.wav) |
| Happy | [HAPPY-pitch1.0.wav](model/HAPPY-pitch1.0.wav) | [HAPPY-pitch1.2.wav](model/HAPPY-pitch1.2.wav) | [HAPPY-pitch1.3.wav](model/HAPPY-pitch1.3.wav) |
| Serious | [SERIOUS-pitch1.0.wav](model/SERIOUS-pitch1.0.wav) | [SERIOUS-pitch1.2.wav](model/SERIOUS-pitch1.2.wav) | [SERIOUS-pitch1.3.wav](model/SERIOUS-pitch1.3.wav) |

The files are 24 kHz mono. They were made by `pipeline/run_all.sh` stage 6, directly from `models/gujarati-voca.pt`.

## `training-data/`: what the model learned from

Eleven clips of IndicF5 speaking in the reference voice. Every clip in [`dataset/`](../dataset/) was made this way. They cover questions, exclamations and statements in each style. [`training-data/README.txt`](training-data/README.txt) lists each clip's text.

Comparing the two folders shows what distillation keeps and what it loses. The 4.5M-parameter model is about 70 times smaller than IndicF5 (~336M parameters).

Licence: CC BY-SA 4.0.
