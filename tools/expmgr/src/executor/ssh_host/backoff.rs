//! When to try an unreachable host again: 15 s after the first failure, then doubling up to 5 min, from the start
//! after an answer. Every attempt may run the user's ProxyCommand (Colab's CLI), so a dead host is not asked every tick

/// The wait after the first failure
const FIRST: f64 = 15.0;
/// The longest wait between two attempts
const LONGEST: f64 = 300.0;

#[derive(Debug, Default)]
pub(super) struct Backoff {
    /// Since when the host does not answer
    since: Option<f64>,
    /// Failures in a row
    failures: u32,
    /// When the next attempt is due (with `since`)
    next: f64,
}

impl Backoff {
    /// Whether the host may be asked at `now`
    pub fn due(&self, now: f64) -> bool {
        self.since.is_none() || now >= self.next
    }

    pub fn since(&self) -> Option<f64> {
        self.since
    }

    /// Seconds until the next attempt
    pub fn wait(&self, now: f64) -> f64 {
        if self.since.is_some() { (self.next - now).max(0.0) } else { 0.0 }
    }

    /// An attempt at `now` failed: whether it is the first (the host just became unreachable)
    pub fn failed(&mut self, now: f64) -> bool {
        let first = self.since.is_none();
        self.since.get_or_insert(now);
        self.next = now + (FIRST * 2f64.powi(self.failures.min(16) as i32)).min(LONGEST);
        self.failures += 1;
        first
    }

    /// An attempt succeeded: since when the host did not answer, if it did not
    pub fn succeeded(&mut self) -> Option<f64> {
        self.failures = 0;
        self.since.take()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waits_double_up_to_five_minutes_and_reset_on_an_answer() {
        let mut b = Backoff::default();
        assert!(b.due(0.0));
        assert!(b.failed(100.0), "the first failure");
        assert_eq!((b.since(), b.wait(100.0)), (Some(100.0), 15.0));
        assert!(!b.due(114.9) && b.due(115.0));
        let mut at = 115.0;
        let mut waits = vec![];
        for _ in 0..6 {
            assert!(!b.failed(at), "a later failure");
            waits.push(b.wait(at));
            at += b.wait(at);
        }
        assert_eq!(waits, [30.0, 60.0, 120.0, 240.0, 300.0, 300.0]);
        assert_eq!(b.since(), Some(100.0), "since the first failure");
        assert_eq!(b.succeeded(), Some(100.0));
        assert!(b.due(at) && b.since().is_none());
        assert!(b.failed(at + 1.0));
        assert_eq!(b.wait(at + 1.0), 15.0, "from the start");
    }
}
