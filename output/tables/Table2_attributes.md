**Table2_attributes.** Seismic attributes used as clustering features.

| Attribute                     | Definition                        | Hydrocarbon relevance                                    | Reference                          | Log-transformed   | Window channel   |
|:------------------------------|:----------------------------------|:---------------------------------------------------------|:-----------------------------------|:------------------|:-----------------|
| Amplitude                     | x(t) / RMS(ROI)                   | Polarity and amplitude of reflections (bright/dim spots) | Brown (2011)                       | no                | yes              |
| Instantaneous amplitude       | A(t) = |x(t) + iH[x](t)|          | Reflection strength; bright-spot DHI                     | Taner et al. (1979)                | yes               | yes              |
| Cosine of instantaneous phase | cos φ(t)                          | Reflector continuity; flat spots and terminations        | Taner et al. (1979)                | no                | no               |
| Instantaneous frequency       | f(t) = (1/2π) dφ/dt (A²-weighted) | Low-frequency shadows beneath gas                        | Barnes (1993); Taner et al. (1979) | no                | yes              |
| Instantaneous bandwidth       | |d ln A/dt| / 2π                  | Absorption / attenuation                                 | Barnes (1993)                      | yes               | no               |
| RMS amplitude                 | √(mean x² over window)            | Windowed amplitude anomaly                               | Chopra & Marfurt (2007)            | yes               | no               |
| Sweetness                     | A(t) / √f(t)                      | Sand-prone, gas-charged intervals                        | Hart (2008)                        | yes               | no               |
| Relative acoustic impedance   | ∫x dt (low-cut)                   | Impedance contrast; lithology/fluid                      | Latimer et al. (2000)              | no                | no               |
| Spectral magnitude (low)      | |x ⊛ g(f_low)|                    | Low-frequency energy anomalies                           | Castagna et al. (2003)             | yes               | no               |
| Spectral magnitude (high)     | |x ⊛ g(f_high)|                   | High-frequency energy loss below gas                     | Castagna et al. (2003)             | yes               | no               |
| Low/high spectral ratio       | ln(A_low / A_high)                | Frequency-dependent attenuation (gas)                    | Castagna et al. (2003)             | no                | no               |