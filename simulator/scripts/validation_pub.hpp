


#pragma once
#include <stdexcept>
#include <ostream>

Ad advertise(const Domain& d, string level) {
    Ad output;
    output.reserve(36);
    for (int u: d.border) for (int v: d.border) {
        if (u == v) continue;
        Path cur = solve(d, u, v, 0.0);
        if (cur.bw < 0.0) continue;
        auto put = [&](const Path& p, int variant) {
            output.push_back(Entry{u, v, variant, p.delay, p.bw, p.loss});
        };
        auto wider = [&]() {
            Path next = solve(d, u, v, cur.bw * (1.0 + 1e-6) + 1e-6);
            if (next.bw <= cur.bw) return false;
            cur = std::move(next);
            return true;
        };
        if (level == "elig") {
            if (cur.bw <= 0) wider();
            put(cur, 0);
        } else if (level == "p2" || level == "p3") {
            put(cur, 0);
            int limit = (level == "p2") ? 2 : 3;
            for (int i = 1; i < limit && wider(); ++i) put(cur, i);
        } else if (level == "wide") {
            while (wider()) {}
            put(cur, 0);
        } else if (level == "fastwide") {
            Path fast = cur.bw >= 20.0 - 1e-9 ? cur : solve(d, u, v, 20.0);
            while (wider()) {}
            if (fast.bw >= 0) put(fast, 0);
            if (fast.bw < 0 || cur.bw != fast.bw || cur.delay != fast.delay
                    || cur.loss != fast.loss) put(cur, 1);
        } else throw std::invalid_argument("unknown summary");
    }
    return output;
}



struct Budget {
    static constexpr int burst = 1536;
    int rate, quota, ticks = 0;
    int skipped_timer=0, skipped_drift=0, blocked_by_quota=0;
    vector<int> credit = vector<int>(12, burst);
    vector<int> spent = vector<int>(12, 0);
    vector<int> warm_bytes, initial_credit;
    explicit Budget(int r) : rate(r), quota(400*r) {
        if (r != 0 && r != 32 && r != 96) throw std::invalid_argument("bad rate");
    }
    void step(int idx) {
        if (idx != ticks++) throw std::logic_error("unexpected offer index");
        if (idx == 400) {
            warm_bytes = spent;
            initial_credit = credit;
            fill(spent.begin(), spent.end(), 0);
            quota = 1600 * rate;
            skipped_timer = skipped_drift = blocked_by_quota = 0;
        }
        for (int &x: credit) x = min(burst, x + rate);
    }
    bool pay(int domain, int bytes, bool periodic) {
        if (domain < 0 || domain >= 12 || bytes <= 0 || bytes > burst)
            throw std::logic_error("invalid publication");
        if (rate) {
            bool over = spent[domain] + bytes > quota;
            if (over || credit[domain] < bytes) {
                if (over) ++blocked_by_quota;
                if (periodic) ++skipped_timer;
                else ++skipped_drift;
                return false;
            }
            credit[domain] -= bytes;
        }
        spent[domain] += bytes;
        return true;
    }
    void dump(ostream& os) const {
        auto emit = [&](const vector<int>& x){
            os << '[';
            for (size_t i=0; i<x.size(); ++i) {
                if (i) os << ',';
                os << x[i];
            }
            os << ']';
        };
        os << "{\"spent\":"; emit(spent);
        os << ",\"warm_bytes\":"; emit(warm_bytes);
        os << ",\"initial_credit\":"; emit(initial_credit);
        os << ",\"credit\":"; emit(credit);
        os << ",\"skipped_timer\":" << skipped_timer
           << ",\"skipped_drift\":" << skipped_drift
           << ",\"blocked_by_quota\":" << blocked_by_quota
           << ",\"ticks\":" << ticks << '}';
    }
};

