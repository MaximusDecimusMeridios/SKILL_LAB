import numpy as np


class ReasenbergJonesModel:
    """
    Reasenberg & Jones (1989) generic aftershock forecasting model.
    Default parameters correspond to the classic Generic California model.
    """

    def __init__(self, a: float = -1.67, b: float = 0.91, c: float = 0.05, p: float = 1.08):
        self.a = a  # Productivity parameter
        self.b = b  # Gutenberg-Richter b-value
        self.c = c  # Omori time offset (days)
        self.p = p  # Omori power-law decay exponent

    def rate(self, t: float | np.ndarray, m_main: float, m_min: float) -> float | np.ndarray:
        """
        Instantaneous daily rate of aftershocks with magnitude >= m_min at time t (days).
        """
        numerator = 10 ** (self.a + self.b * (m_main - m_min))
        denominator = (t + self.c) ** self.p
        return numerator / denominator

    def expected_count(self, t1: float, t2: float, m_main: float, m_min: float) -> float:
        """
        Expected number of aftershocks with magnitude >= m_min between t1 and t2 (days).
        """
        if t2 <= t1 or t1 < 0:
            raise ValueError("Require 0 <= t1 < t2.")

        k = 10 ** (self.a + self.b * (m_main - m_min))

        if np.isclose(self.p, 1.0):
            integral = np.log((t2 + self.c) / (t1 + self.c))
        else:
            integral = ((t2 + self.c) ** (1 - self.p) - (t1 + self.c) ** (1 - self.p)) / (1 - self.p)

        return float(k * integral)

    def probability(self, t1: float, t2: float, m_main: float, m_min: float) -> float:
        """
        Probability of observing at least one aftershock with magnitude >= m_min in [t1, t2].
        """
        n_expected = self.expected_count(t1, t2, m_main, m_min)
        return float(1.0 - np.exp(-n_expected))


# --- Example Usage ---
if __name__ == "__main__":
    # Initialize with Reasenberg & Jones (1989) Generic California parameters
    rj = ReasenbergJonesModel(a=-1.67, b=0.91, c=0.05, p=1.08)

    m_main = 6.5  # Mainshock magnitude
    t_start, t_end = 0.0, 7.0  # First 7 days after mainshock

    for m_thresh in [3.0, 4.0, 5.0, 6.5]:
        n_events = rj.expected_count(t_start, t_end, m_main, m_thresh)
        prob = rj.probability(t_start, t_end, m_main, m_thresh)
        print(f"M >= {m_thresh:.1f} | Expected count: {n_events:6.2f} | Prob (>=1 event): {prob * 100:5.1f}%")
