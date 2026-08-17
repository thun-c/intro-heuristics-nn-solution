// 学習データ生成に実際に使った、著者自身の元延長戦1位提出を
// 反復回数固定の教師として切り出したものです。
// このコードはtatyamさんの解法で初期解を生成し、
// omiさんの解法を参考に焼きなます方針を採用した。
/**tatyamさん解説***************************************************/
// https://atcoder.jp/contests/intro-heuristics/editorial/6888
// 今後 W 日間で同じコンテストを複数回開催しないと仮定し,
// W 日後の満足度を最大化するようなコンテストの開き方を求める

#pragma GCC optimize("Ofast")
#include <bits/stdc++.h>
using namespace std;

#ifndef TEACHER_RANDOM_SEED
#define TEACHER_RANDOM_SEED 0
#endif

#ifndef TEACHER_SEARCH_ITERATIONS
#define TEACHER_SEARCH_ITERATIONS 30000000
#endif

constexpr int SEARCH_STEP_UNIT = 100;

// メルセンヌツイスターによる乱数生成器
mt19937 mt(TEACHER_RANDOM_SEED);
// 0から1の一様乱数生成器
uniform_real_distribution<double> dist(0.0, 1.0);
// メルセンヌツイスターによる乱数生成器から0から1の一様乱数を生成する関数
double mt_d() { return dist(mt); }

constexpr int D = 365; // 日数
constexpr int CN = 26; // コンテストの種類数
int c[CN], s[D][CN];
constexpr int W = 20; //
int a[W][D];
int last[D];
// input : N * M cost matrix (bipatite graph)
// output : {cost, matching} size-N matching with minimum cost
// constraint : N <= M, time : O(N^2 M)
vector<int> hungarian() {
  constexpr int n = W + 1, m = D + 1;
  assert(n <= m);
  vector<int> u(n), v(m), p(m), ans(n - 1);
  for (int i = 1; i < n; i++) {
    p[0] = i;
    int j0 = 0; // add "dummy" worker 0
    vector<int> dist(m, INT_MAX), pre(m, -1);
    vector<bool> done(m + 1);
    do { // dijkstra
      done[j0] = true;
      int i0 = p[j0], j1, delta = INT_MAX;
      for (int j = 1; j < m; j++)
        if (!done[j]) {
          int cur = a[i0 - 1][j - 1] - u[i0] - v[j];
          if (cur < dist[j])
            dist[j] = cur, pre[j] = j0;
          if (dist[j] < delta)
            delta = dist[j], j1 = j;
        }
      for (int j = 0; j < m; j++) {
        if (done[j])
          u[p[j]] += delta, v[j] -= delta;
        else
          dist[j] -= delta;
      }
      j0 = j1;
    } while (p[j0]);
    while (j0) { // update alternating path
      int j1 = pre[j0];
      p[j0] = p[j1], j0 = j1;
    }
  }
  for (int j = 1; j < m; j++)
    if (p[j])
      ans[p[j] - 1] = j - 1;
  return ans; // min cost
}
int make_contest(int day) {
  const int W = min(::W, D - day);
  memset(a, 0x00, sizeof a);
  for (int w = 0; w < W; w++) {
    for (int t = 0; t < CN; t++) {
      a[w][t] = -(s[day + w][t] + c[t] * (last[t] + w) * (W - w));
    }
  }
  return hungarian()[0];
}
vector<int> tatyam_main() {
  vector<int> contests(D);
  for (int day = 0; day < D; day++) {
    for (int &l : last)
      l++;
    flush(cerr);
    const int t = make_contest(day);
    contests[day] = t;
    last[t] = 0;
  }
  return contests;
}

// コンテストが開催されなかった期間の満足度の下がり具合は、
// c[i]*(1+2+3+...+(elapsed-1))
// で表される
// (1+2+3+...+(elapsed-1))は、和の公式により
// elapsed*(elapsed-1)/2
// と計算できるので、これを計算する
inline int day_cumsum(const int last_day, const int now_day) {
  int elapsed = now_day - last_day;
  return elapsed * (elapsed - 1) / 2;
}

// now_dayを基準に、そのコンテストが最後に開催された日と次に開催された日
// それぞれに開催されなかった期間がある。
// これらの期間の満足度の下がり具合の係数を計算する。
// これはday_cumsum(last_day, now_day) + day_cumsum(now_day,
// next_day)で計算でき、 (now_day-last_day)*(now_day-last_day-1)/2 +
// (next_day-now_day)*(next_day-now_day-1)/2
// ((now_day-last_day)^2-(now_day-last_day) +
// (next_day-now_day)^2-(next_day-now_day))/2
// ((now_day-last_day)^2+ (next_day-now_day)^2+last_day-next_day)/2
// となる。
inline int day_cumsum(const int last_day, const int now_day,
                      const int next_day) {
  int elapsed_left = now_day - last_day;
  elapsed_left *= elapsed_left;
  int elapsed_right = next_day - now_day;
  elapsed_right *= elapsed_right;
  return (elapsed_left + elapsed_right + last_day - next_day) / 2;
}

class State {
private:
public:
  // contests_[d]はd日目に開かれるコンテスト
  vector<int> contests_;
  int score;
  // [コンテスト][日付]の組から見た前回そのコンテストが開かれた日付
  vector<vector<int>> last_days_;
  // [コンテスト][日付]の組から見た次回そのコンテストが開かれる日付
  vector<vector<int>> next_days_;

  State()
      : contests_(tatyam_main())
  // State() : contests_(D)
  {
    // for (int i = 0; i < D; i++)
    // {
    //     cerr << i << " " << contests_[i] << endl;
    // }

    // for (int i = 0; i < D; i++)
    //     contests_[i] = mt() % CN;
    last_days_ = vector<vector<int>>(CN, vector<int>(366, -1));
    next_days_ = vector<vector<int>>(CN, vector<int>(366, 365));
    for (int d = 0; d < D; d++) {
      for (int i = 0; i < CN; i++)
        last_days_[i][d + 1] = last_days_[i][d];
      last_days_[contests_[d]][d + 1] = d;
    }
    for (int d = D - 1; d >= 0; d--) {
      for (int i = 0; i < CN; i++)
        next_days_[i][d] = next_days_[i][d + 1];
      next_days_[contests_[d]][d] = d;
    }
    score = compute_whole_score();
    cerr << "first_score\t" << score << endl;
  }

  // スコアを差分ではなく全体で計算する
  int compute_whole_score() {
    int satisfy = 1e6;
    vector<int> lst(CN);
    for (int d = 0; d < D; d++) {
      int bef_lst = lst[contests_[d]];
      lst[contests_[d]] = d + 1;
      satisfy += s[d][contests_[d]];
      satisfy -= c[contests_[d]] * day_cumsum(bef_lst, d + 1);
    }
    for (int i = 0; i < CN; i++) {
      satisfy -= c[i] * day_cumsum(lst[i], D + 1);
    }
    return satisfy;
  }

  // コンテストの開催日をdからd2に移動したときのスコアの変化を計算する
  int try_shift(int d, int d2) {
    int i = contests_[d];
    int prev = last_days_[i][d];
    int next = next_days_[i][d + 1];
    int before = s[d][i] - c[i] * (day_cumsum(prev, d, next));
    int after = (d2 == -1 ? -c[i] * day_cumsum(prev, next)
                          : s[d2][i] - c[i] * (day_cumsum(prev, d2, next)));
    return after - before;
  }
  // コンテストiを日付dに挿入したときのスコアの変化を計算する
  int try_insert(int d, int i) {
    int prev = last_days_[i][d];
    int next = next_days_[i][d + 1];
    int before = -c[i] * day_cumsum(prev, next);
    int after = s[d][i] - c[i] * (day_cumsum(prev, d, next));
    return after - before;
  }
  void update(int i, int prev, int d2, int next) {
    for (int d = prev + 1; d <= d2; d++) {
      last_days_[i][d] = prev;
      next_days_[i][d] = d2;
    }
    for (int d = d2 + 1; d <= next; d++) {
      last_days_[i][d] = d2;
      next_days_[i][d] = next;
    }
  }
  void change(int d, int i) {
    int j = contests_[d];
    int prev1 = last_days_[i][d];
    int next1 = next_days_[i][d + 1];
    int prev2 = last_days_[j][d];
    int next2 = next_days_[j][d + 1];
    contests_[d] = i;
    update(i, prev1, d, next1);
    for (int d = prev2 + 1; d <= next2; d++) {
      last_days_[j][d] = prev2;
      next_days_[j][d] = next2;
    }
  }
  bool dfs(int d, int diff, int diff0, vector<bool> &used, int s, int depth) {
    if (d != s)
      if (s == -1) {
        int diff2 = diff + diff0 + try_shift(d, -1);
        if (diff2 > 0) {
          score += diff2;
          return true;
        }
      } else {
        int i = contests_[d];
        if (last_days_[i][d] + 1 <= s && s < next_days_[i][d + 1]) {
          int diff2 = diff + try_shift(d, s);
          if (diff2 > 0) {
            score += diff2;
            change(s, i);
            return true;
          }
        }
      }
    int i = contests_[d];
    int prev = last_days_[i][d];
    int next = next_days_[i][d + 1];
    if (depth < 2) {
      for (int d2 = prev + 1; d2 < next; d2++) {
        if (used[contests_[d2]])
          continue;
        int diff2 = diff + try_shift(d, d2);
        if (diff2 > 0) {
          int j = contests_[d2];
          used[j] = true;
          bool ok = dfs(d2, diff2, diff0, used, s, depth + 1);
          used[j] = false;
          if (ok) {
            change(d2, i);
            return true;
          }
        }
      }
    } else if (s != -1) {
      int max_diff = 0;
      int max_d2 = -1;
      for (int d2 = prev + 1; d2 < next; d2++) {
        if (used[contests_[d2]])
          continue;
        int new_diff = diff + try_shift(d, d2);
        if (max_diff < new_diff) {
          max_diff = new_diff;
          max_d2 = d2;
        }
      }
      if (max_diff > 0) {
        used[contests_[max_d2]] = true;
        bool ok = dfs(max_d2, max_diff, diff0, used, s, depth + 1);
        used[contests_[max_d2]] = false;
        if (ok) {
          change(max_d2, i);
          return true;
        }
      }
    }
    return false;
  }
};

State simulatedAnnealingWithFixedIterations(
    const int iteration_limit,   // 探索回数
    const double start_temp,     // 開始温度
    const double end_temp,       // 終了温度
    const double insert_ratio,   // 挿入操作の割合
    const double diff_ratio)     // 差分の割合
{
  State state = State();
  vector<bool> used(CN, false);
  int cnt = 0;
  int best_score = state.score;
  State best = State(state);

  while (cnt < iteration_limit) {
    // 固定探索回数に対して進捗率を決める。時間依存にしないことで教師生成を再現可能にする。
    double elapsed_rate = static_cast<double>(cnt) / iteration_limit;
    // 線形に温度を下げる
    double temp = start_temp + (end_temp - start_temp) * elapsed_rate;
    // 指数的に温度を下げる
    // double temp = powf(start_temp, 1.0 - elapsed_rate) * powf(end_temp,
    // elapsed_rate);
    int step_unit = min(SEARCH_STEP_UNIT, iteration_limit - cnt);
    for (int _ = 0; _ < step_unit; _++) {
      int add = (-temp * log(mt_d()));

      if (mt_d() < insert_ratio) {
        int d = mt() % D;
        int i = mt() % CN;
        if (state.contests_[d] == i)
          continue;
        int j = state.contests_[d];
        int diff = state.try_insert(d, i);
        used[i] = used[j] = true;
        if (state.dfs(d, add + diff * diff_ratio, diff - diff * diff_ratio,
                      used, -1, 0)) {
          state.change(d, i);
          state.score -= add;
        }
        used[i] = used[j] = false;
      } else {
        int s = mt() % D;
        int i = state.contests_[s];
        used[i] = true;
        if (state.dfs(s, add, 0, used, s, 0))
          state.score -= add;
        used[i] = false;
      }
      if (best_score < state.score) {
        best_score = state.score;
        best = State(state);
      }
    }
    cnt += step_unit;
  }
  cerr << cnt << "\t" << best_score << endl;
  return best;
}
void input() {
  cin >> c[0];
  for (int i = 0; i < CN; i++)
    cin >> c[i];
  for (int i = 0; i < D; i++)
    for (int j = 0; j < CN; j++)
      cin >> s[i][j];
}

int main() {
  input();
  auto S = simulatedAnnealingWithFixedIterations(
      /*iteration_limit*/ TEACHER_SEARCH_ITERATIONS,
      /*start_temp*/ 850,
      /*end_temp*/ 440,
      /*insert_ratio*/ 0.6,
      /*diff_ratio*/ 0.09);
  cerr << "score: " << S.compute_whole_score() << endl;
  for (int i = 0; i < D; i++)
    cout << S.contests_[i] + 1 << endl;
}
