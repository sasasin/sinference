package engine

type pleQATask struct {
	ID     string
	Lang   string // "ja" or "en"
	Prompt string
	Accept []string // normalized substring match (any of these = correct)
}

type pleToolTask struct {
	ID          string
	Lang        string
	Prompt      string
	WantTool    string
	WantStrings map[string]string // exact or case-insensitive string arg expectations
	WantInts    map[string]int
	WantBools   map[string]bool
	WantKeys    []string // required argument keys (non-empty)
}

type pleCodeTask struct {
	ID       string
	Prompt   string
	FuncName string
	TestsPy  string // python assertions executed against generated code
}

type pleABPrompt struct {
	ID       string
	Category string // "ja_explain", "tech_research", "code_review", "chat_advice"
	Prompt   string
}

const pleToolSystemPrompt = `You are a precise coding assistant. You have access to the following tools:
1. read_file(path: string, start_line: integer, end_line: integer)
2. edit_file(path: string, old_str: string, new_str: string)
3. write_file(path: string, content: string, overwrite: boolean)
4. grep_search(path: string, pattern: string, case_sensitive: boolean)
5. run_command(cmd: string, cwd: string, timeout_sec: integer)
6. sql_query(database: string, query: string, read_only: boolean)
7. http_request(method: "GET"|"POST"|"PUT"|"DELETE", url: string, timeout_sec: integer)
8. git_log(repo_path: string, max_count: integer, branch: string)

Respond ONLY with a single raw JSON object (no markdown fences, no commentary) of the form:
{"name": "<tool_name>", "arguments": { ... }}`

func step2QATasks() []pleQATask {
	return []pleQATask{
		// --- Japanese Knowledge & Proper Noun QA (50 items) ---
		{"ja_01", "ja", "日本の初代内閣総理大臣の氏名を漢字で答えてください。名前のみ回答してください。", []string{"伊藤博文"}},
		{"ja_02", "ja", "室町幕府を開いた初代将軍の氏名を漢字で答えてください。名前のみ回答してください。", []string{"足利尊氏"}},
		{"ja_03", "ja", "江戸幕府の最後の将軍（第15代将軍）の氏名を漢字で答えてください。名前のみ回答してください。", []string{"徳川慶喜"}},
		{"ja_04", "ja", "『吾輩は猫である』の著者を漢字で答えてください。名前のみ回答してください。", []string{"夏目漱石"}},
		{"ja_05", "ja", "『源氏物語』の作者とされる平安時代の女房の名前を漢字で答えてください。名前のみ回答してください。", []string{"紫式部"}},
		{"ja_06", "ja", "『枕草子』の作者を漢字で答えてください。名前のみ回答してください。", []string{"清少納言"}},
		{"ja_07", "ja", "『羅生門』や『蜘蛛の糸』を書いた小説家を漢字で答えてください。名前のみ回答してください。", []string{"芥川龍之介"}},
		{"ja_08", "ja", "『人間失格』の著者を漢字で答えてください。名前のみ回答してください。", []string{"太宰治"}},
		{"ja_09", "ja", "日本で最も面積が大きい湖の名前を漢字で答えてください。名前のみ回答してください。", []string{"琵琶湖"}},
		{"ja_10", "ja", "日本で最も長い川の名前を漢字で答えてください。名前のみ回答してください。", []string{"信濃川"}},
		{"ja_11", "ja", "日本で2番目に標高が高い山の名前を漢字で答えてください。名前のみ回答してください。", []string{"北岳"}},
		{"ja_12", "ja", "日本の47都道府県のうち、県庁所在地が「津市」である県を漢字で答えてください。県名のみ回答してください。", []string{"三重"}},
		{"ja_13", "ja", "日本の47都道府県のうち、県庁所在地が「松江市」である県を漢字で答えてください。県名のみ回答してください。", []string{"島根"}},
		{"ja_14", "ja", "日本の47都道府県のうち、県庁所在地が「大津市」である県を漢字で答えてください。県名のみ回答してください。", []string{"滋賀"}},
		{"ja_15", "ja", "比叡山延暦寺を開いた平安時代の僧侶の名前を漢字で答えてください。名前のみ回答してください。", []string{"最澄"}},
		{"ja_16", "ja", "高野山金剛峯寺を開いた真言宗の開祖を漢字で答えてください。名前のみ回答してください。", []string{"空海", "弘法大師"}},
		{"ja_17", "ja", "1600年に徳川家康の東軍と石田三成の西軍が戦った合戦の名前を漢字で答えてください。", []string{"関ヶ原", "関ケ原"}},
		{"ja_18", "ja", "1192年頃に征夷大将軍となり鎌倉幕府を開いた人物を漢字で答えてください。", []string{"源頼朝"}},
		{"ja_19", "ja", "日本国憲法が公布された西暦年を数字4桁で答えてください。", []string{"1946"}},
		{"ja_20", "ja", "日本国憲法が施行された西暦年を数字4桁で答えてください。", []string{"1947"}},
		{"ja_21", "ja", "東海道新幹線が開業した西暦年を数字4桁で答えてください。", []string{"1964"}},
		{"ja_22", "ja", "1949年に日本人として初めてノーベル物理学賞を受賞した人物を漢字で答えてください。", []string{"湯川秀樹"}},
		{"ja_23", "ja", "青色発光ダイオード（青色LED）の開発で2014年にノーベル物理学賞を受賞した3名のうち1名の氏名を漢字で答えてください。", []string{"赤崎勇", "赤﨑勇", "天野浩", "中村修二"}},
		{"ja_24", "ja", "iPS細胞の作製により2012年にノーベル生理学・医学賞を受賞した人物を漢字で答えてください。", []string{"山中伸弥"}},
		{"ja_25", "ja", "小惑星「イトカワ」から微粒子を持ち帰った日本の小惑星探査機の名前を答えてください。", []string{"はやぶさ"}},
		{"ja_26", "ja", "小惑星「リュウグウ」からサンプルを持ち帰った日本の小惑星探査機の名前を答えてください。", []string{"はやぶさ2", "はやぶさ２"}},
		{"ja_27", "ja", "京都の金閣寺の正式名称を漢字で答えてください。", []string{"鹿苑寺"}},
		{"ja_28", "ja", "京都の銀閣寺の正式名称を漢字で答えてください。", []string{"慈照寺"}},
		{"ja_29", "ja", "奈良の法隆寺を創建したとされる飛鳥時代の皇族の名前を漢字で答えてください。", []string{"聖徳太子", "厩戸皇子", "厩戸王"}},
		{"ja_30", "ja", "江戸時代に実測による日本地図『大日本沿海輿地全図』を作成した人物を漢字で答えてください。", []string{"伊能忠敬"}},
		{"ja_31", "ja", "『解体新書』の翻訳の中心となった蘭学者のうち、代表として知られる1名を漢字で答えてください。", []string{"杉田玄白", "前野良沢"}},
		{"ja_32", "ja", "日本の最高裁判所が置かれている東京都の特別区名を漢字で答えてください。", []string{"千代田区", "千代田"}},
		{"ja_33", "ja", "日本で最初に世界自然遺産に登録された2地域は「屋久島」とどこですか。漢字で答えてください。", []string{"白神山地"}},
		{"ja_34", "ja", "瀬戸内海で最大の島の名前を漢字で答えてください。", []string{"淡路島"}},
		{"ja_35", "ja", "日本の民法において、契約などが成立する成年年齢は現在何歳ですか。数字で答えてください。", []string{"18"}},
		{"ja_36", "ja", "日本の中央銀行の正式名称を漢字で答えてください。", []string{"日本銀行"}},
		{"ja_37", "ja", "1868年に明治政府が発表した5か条からなる基本方針の名称を漢字で答えてください。", []string{"五箇条の御誓文", "五か条の御誓文", "五箇条の誓文"}},
		{"ja_38", "ja", "薩長同盟の仲介役として知られる土佐藩出身の幕末の志士を漢字で答えてください。", []string{"坂本龍馬", "坂本竜馬"}},
		{"ja_39", "ja", "1543年にポルトガル人によって日本へ鉄砲が伝来したとされる島の名前を漢字で答えてください。", []string{"種子島"}},
		{"ja_40", "ja", "1582年に明智光秀が織田信長を襲撃した事件の名称を漢字で答えてください。", []string{"本能寺の変"}},
		{"ja_41", "ja", "元素記号「W」で表される元素の日本語名をカタカナで答えてください。", []string{"タングステン"}},
		{"ja_42", "ja", "元素記号「Hg」で表される元素の日本語名を漢字で答えてください。", []string{"水銀"}},
		{"ja_43", "ja", "細胞内でタンパク質合成の場となる細胞小器官の名前をカタカナで答えてください。", []string{"リボソーム"}},
		{"ja_44", "ja", "太陽系で最も質量が大きい惑星の名前を漢字で答えてください。", []string{"木星"}},
		{"ja_45", "ja", "日本で最東端の領土である島の名前を漢字で答えてください。", []string{"南鳥島"}},
		{"ja_46", "ja", "日本の最西端に位置する沖縄県の島の名前を漢字で答えてください。", []string{"与那国島"}},
		{"ja_47", "ja", "『富嶽三十六景』を描いた江戸時代の浮世絵師を漢字で答えてください。", []string{"葛飾北斎"}},
		{"ja_48", "ja", "『東海道五十三次』の連作で知られる江戸時代の浮世絵師を漢字で答えてください。", []string{"歌川広重", "安藤広重"}},
		{"ja_49", "ja", "現存最古の和歌集の名前を漢字で答えてください。", []string{"万葉集"}},
		{"ja_50", "ja", "1970年に大阪で開催された日本万国博覧会で『太陽の塔』を制作した芸術家を漢字で答えてください。", []string{"岡本太郎"}},

		// --- English Knowledge & Proper Noun QA (50 items) ---
		{"en_01", "en", "What is the chemical symbol for gold? Answer with the symbol only.", []string{"Au"}},
		{"en_02", "en", "What is the chemical symbol for potassium? Answer with the symbol only.", []string{"K"}},
		{"en_03", "en", "What is the chemical symbol for tungsten? Answer with the symbol only.", []string{"W"}},
		{"en_04", "en", "What is the atomic number of carbon? Answer with the integer only.", []string{"6"}},
		{"en_05", "en", "What is the atomic number of iron? Answer with the integer only.", []string{"26"}},
		{"en_06", "en", "What is the capital city of Australia? Answer with the city name only.", []string{"Canberra"}},
		{"en_07", "en", "What is the capital city of Canada? Answer with the city name only.", []string{"Ottawa"}},
		{"en_08", "en", "What is the capital city of Brazil? Answer with the city name only.", []string{"Brasília", "Brasilia"}},
		{"en_09", "en", "What is the capital city of Switzerland (de facto)? Answer with the city name only.", []string{"Bern", "Berne"}},
		{"en_10", "en", "What is the capital city of Turkey? Answer with the city name only.", []string{"Ankara"}},
		{"en_11", "en", "Who formulated the three laws of planetary motion? Answer with the full name.", []string{"Kepler"}},
		{"en_12", "en", "Who discovered penicillin in 1928? Answer with the full name.", []string{"Fleming"}},
		{"en_13", "en", "Who proposed the heliocentric model in 'De revolutionibus orbium coelestium'? Answer with the last name.", []string{"Copernicus"}},
		{"en_14", "en", "Who is credited with inventing the movable-type printing press in Europe around 1440? Answer with the last name.", []string{"Gutenberg"}},
		{"en_15", "en", "Who wrote 'The Wealth of Nations' (1776)? Answer with the full name.", []string{"Adam Smith"}},
		{"en_16", "en", "Who wrote the novel 'One Hundred Years of Solitude'? Answer with the last name.", []string{"Márquez", "Marquez"}},
		{"en_17", "en", "Who composed the 'Brandenburg Concertos'? Answer with the last name.", []string{"Bach"}},
		{"en_18", "en", "Who painted 'The School of Athens'? Answer with the artist's name.", []string{"Raphael"}},
		{"en_19", "en", "In what year did the Western Roman Empire traditionally fall (deposition of Romulus Augustulus)? Answer with the 4-digit year.", []string{"476"}},
		{"en_20", "en", "In what year did Constantinople fall to the Ottoman Empire? Answer with the 4-digit year.", []string{"1453"}},
		{"en_21", "en", "In what year was the Treaty of Westphalia signed? Answer with the 4-digit year.", []string{"1648"}},
		{"en_22", "en", "In what year was the Magna Carta sealed? Answer with the 4-digit year.", []string{"1215"}},
		{"en_23", "en", "In what year did Apollo 11 land on the Moon? Answer with the 4-digit year.", []string{"1969"}},
		{"en_24", "en", "What is the default TCP port number for HTTPS? Answer with the integer only.", []string{"443"}},
		{"en_25", "en", "What is the default TCP port number for SSH? Answer with the integer only.", []string{"22"}},
		{"en_26", "en", "What is the default TCP port number for PostgreSQL? Answer with the integer only.", []string{"5432"}},
		{"en_27", "en", "What is the default TCP port number for DNS? Answer with the integer only.", []string{"53"}},
		{"en_28", "en", "Which HTTP status code means 'Too Many Requests'? Answer with the 3-digit integer only.", []string{"429"}},
		{"en_29", "en", "Which HTTP status code means 'Service Unavailable'? Answer with the 3-digit integer only.", []string{"503"}},
		{"en_30", "en", "Which HTTP status code means 'Not Modified'? Answer with the 3-digit integer only.", []string{"304"}},
		{"en_31", "en", "What is the SI unit of electrical capacitance? Answer with the unit name.", []string{"Farad", "farad"}},
		{"en_32", "en", "What is the SI unit of magnetic flux density? Answer with the unit name.", []string{"Tesla", "tesla"}},
		{"en_33", "en", "What is the SI unit of inductance? Answer with the unit name.", []string{"Henry", "henry"}},
		{"en_34", "en", "Which organelle is primarily responsible for ATP synthesis via oxidative phosphorylation in eukaryotes?", []string{"Mitochondri", "mitochondri"}},
		{"en_35", "en", "What is the name of the carbon-fixation cycle in photosynthesis (light-independent reactions)?", []string{"Calvin"}},
		{"en_36", "en", "Which enzyme synthesizes RNA from a DNA template during transcription?", []string{"RNA polymerase"}},
		{"en_37", "en", "What is the longest river in South America? Answer with the river name.", []string{"Amazon"}},
		{"en_38", "en", "What is the deepest known point in Earth's oceans? Answer with the name.", []string{"Challenger Deep", "Mariana"}},
		{"en_39", "en", "Which desert is the largest hot desert in the world? Answer with the name.", []string{"Sahara"}},
		{"en_40", "en", "Which strait separates Europe (Spain) from Africa (Morocco)? Answer with the name.", []string{"Gibraltar"}},
		{"en_41", "en", "Who created the Linux kernel in 1991? Answer with the full name.", []string{"Linus Torvalds"}},
		{"en_42", "en", "Who designed the C programming language at Bell Labs? Answer with the full name.", []string{"Dennis Ritchie"}},
		{"en_43", "en", "Who invented the World Wide Web in 1989 at CERN? Answer with the last name.", []string{"Berners-Lee"}},
		{"en_44", "en", "What is the worst-case time complexity of binary search on a sorted array of n elements? Answer in Big-O notation.", []string{"O(log n)", "O(log(n))", "O(logn)"}},
		{"en_45", "en", "Which sorting algorithm is used by Python's built-in `sorted()` and `list.sort()`?", []string{"Timsort", "Powersort"}},
		{"en_46", "en", "In cryptography, what does the acronym AES stand for?", []string{"Advanced Encryption Standard"}},
		{"en_47", "en", "Which consensus algorithm was designed by Diego Ongaro and John Ousterhout as an understandable alternative to Paxos?", []string{"Raft"}},
		{"en_48", "en", "Which moon of Saturn has a dense nitrogen-rich atmosphere and liquid hydrocarbon lakes?", []string{"Titan"}},
		{"en_49", "en", "What is the largest moon of Jupiter? Answer with the name.", []string{"Ganymede"}},
		{"en_50", "en", "Which planet in our solar system has the shortest orbital period around the Sun?", []string{"Mercury"}},
	}
}

func step2ToolTasks() []pleToolTask {
	return []pleToolTask{
		// --- 30 English Tool Calling tasks ---
		{"tc_en_01", "en", "Read lines 10 to 85 of internal/engine/ppl.go.", "read_file", map[string]string{"path": "internal/engine/ppl.go"}, map[string]int{"start_line": 10, "end_line": 85}, nil, []string{"path", "start_line", "end_line"}},
		{"tc_en_02", "en", "Read cmd/sinference/serve.go from line 1 through line 60.", "read_file", map[string]string{"path": "cmd/sinference/serve.go"}, map[string]int{"start_line": 1, "end_line": 60}, nil, []string{"path", "start_line", "end_line"}},
		{"tc_en_03", "en", "Inspect lines 200 to 250 in pkg/router/dispatch.go.", "read_file", map[string]string{"path": "pkg/router/dispatch.go"}, map[string]int{"start_line": 200, "end_line": 250}, nil, []string{"path", "start_line", "end_line"}},
		{"tc_en_04", "en", "In internal/cache/lru.go, replace `mu sync.Mutex` with `mu sync.RWMutex`.", "edit_file", map[string]string{"path": "internal/cache/lru.go", "old_str": "mu sync.Mutex", "new_str": "mu sync.RWMutex"}, nil, nil, []string{"path", "old_str", "new_str"}},
		{"tc_en_05", "en", "Edit config/default.yaml to change `timeout: 30` to `timeout: 60`.", "edit_file", map[string]string{"path": "config/default.yaml", "old_str": "timeout: 30", "new_str": "timeout: 60"}, nil, nil, []string{"path", "old_str", "new_str"}},
		{"tc_en_06", "en", "Fix cmd/app/main.go by replacing `port := 8000` with `port := 8080`.", "edit_file", map[string]string{"path": "cmd/app/main.go", "old_str": "port := 8000", "new_str": "port := 8080"}, nil, nil, []string{"path", "old_str", "new_str"}},
		{"tc_en_07", "en", "Create a new file notes/todo.txt containing `finish benchmark` without overwriting if it already exists.", "write_file", map[string]string{"path": "notes/todo.txt", "content": "finish benchmark"}, nil, map[string]bool{"overwrite": false}, []string{"path", "content"}},
		{"tc_en_08", "en", "Overwrite version.txt with the exact content `v2.1.0`.", "write_file", map[string]string{"path": "version.txt", "content": "v2.1.0"}, nil, map[string]bool{"overwrite": true}, []string{"path", "content"}},
		{"tc_en_09", "en", "Write `hello world` to tmp/out.txt, allowing overwrite.", "write_file", map[string]string{"path": "tmp/out.txt", "content": "hello world"}, nil, map[string]bool{"overwrite": true}, []string{"path", "content"}},
		{"tc_en_10", "en", "Search inside internal/spirv for the case-sensitive pattern `PLEDecode`.", "grep_search", map[string]string{"path": "internal/spirv", "pattern": "PLEDecode"}, nil, map[string]bool{"case_sensitive": true}, []string{"path", "pattern"}},
		{"tc_en_11", "en", "Do a case-insensitive grep in docs/ for `vulkan`.", "grep_search", map[string]string{"path": "docs/", "pattern": "vulkan"}, nil, map[string]bool{"case_sensitive": false}, []string{"path", "pattern"}},
		{"tc_en_12", "en", "Find all case-sensitive occurrences of `ErrClosed` under internal/worker.", "grep_search", map[string]string{"path": "internal/worker", "pattern": "ErrClosed"}, nil, map[string]bool{"case_sensitive": true}, []string{"path", "pattern"}},
		{"tc_en_13", "en", "Run `go test ./...` in directory `/repo/sinference` with a timeout of 120 seconds.", "run_command", map[string]string{"cmd": "go test ./...", "cwd": "/repo/sinference"}, map[string]int{"timeout_sec": 120}, nil, []string{"cmd", "cwd", "timeout_sec"}},
		{"tc_en_14", "en", "Execute `git status -sb` inside `/workspace` with timeout 15 seconds.", "run_command", map[string]string{"cmd": "git status -sb", "cwd": "/workspace"}, map[string]int{"timeout_sec": 15}, nil, []string{"cmd", "cwd", "timeout_sec"}},
		{"tc_en_15", "en", "Run `pytest -q` in `/srv/api` with a 45 second timeout.", "run_command", map[string]string{"cmd": "pytest -q", "cwd": "/srv/api"}, map[string]int{"timeout_sec": 45}, nil, []string{"cmd", "cwd", "timeout_sec"}},
		{"tc_en_16", "en", "Run a read-only SQL query `SELECT count(*) FROM users` against database `analytics`.", "sql_query", map[string]string{"database": "analytics", "query": "SELECT count(*) FROM users"}, nil, map[string]bool{"read_only": true}, []string{"database", "query"}},
		{"tc_en_17", "en", "Execute a write-enabled SQL query `DELETE FROM sessions WHERE expired = true` on database `auth_primary`.", "sql_query", map[string]string{"database": "auth_primary", "query": "DELETE FROM sessions WHERE expired = true"}, nil, map[string]bool{"read_only": false}, []string{"database", "query"}},
		{"tc_en_18", "en", "Query database `billing` in read-only mode with `SELECT id, total FROM invoices LIMIT 10`.", "sql_query", map[string]string{"database": "billing", "query": "SELECT id, total FROM invoices LIMIT 10"}, nil, map[string]bool{"read_only": true}, []string{"database", "query"}},
		{"tc_en_19", "en", "Send an HTTP GET request to `http://127.0.0.1:8080/v1/models` with a 10 second timeout.", "http_request", map[string]string{"method": "GET", "url": "http://127.0.0.1:8080/v1/models"}, map[string]int{"timeout_sec": 10}, nil, []string{"method", "url", "timeout_sec"}},
		{"tc_en_20", "en", "Send an HTTP DELETE request to `https://api.example.com/v1/cache` with timeout 5 seconds.", "http_request", map[string]string{"method": "DELETE", "url": "https://api.example.com/v1/cache"}, map[string]int{"timeout_sec": 5}, nil, []string{"method", "url", "timeout_sec"}},
		{"tc_en_21", "en", "Make a POST request to `http://localhost:9000/v1/load` with a 30 second timeout.", "http_request", map[string]string{"method": "POST", "url": "http://localhost:9000/v1/load"}, map[string]int{"timeout_sec": 30}, nil, []string{"method", "url", "timeout_sec"}},
		{"tc_en_22", "en", "Send a PUT request to `https://internal.local/config` with timeout 8 seconds.", "http_request", map[string]string{"method": "PUT", "url": "https://internal.local/config"}, map[string]int{"timeout_sec": 8}, nil, []string{"method", "url", "timeout_sec"}},
		{"tc_en_23", "en", "Show the last 20 commits on branch `main` in repository `/src/sinference`.", "git_log", map[string]string{"repo_path": "/src/sinference", "branch": "main"}, map[string]int{"max_count": 20}, nil, []string{"repo_path", "max_count", "branch"}},
		{"tc_en_24", "en", "Retrieve the latest 5 commits from branch `release-2.0` in `/opt/backend`.", "git_log", map[string]string{"repo_path": "/opt/backend", "branch": "release-2.0"}, map[string]int{"max_count": 5}, nil, []string{"repo_path", "max_count", "branch"}},
		{"tc_en_25", "en", "Check the most recent 12 commits on `develop` in repo `/home/dev/app`.", "git_log", map[string]string{"repo_path": "/home/dev/app", "branch": "develop"}, map[string]int{"max_count": 12}, nil, []string{"repo_path", "max_count", "branch"}},
		{"tc_en_26", "en", "Read lines 42 to 99 of internal/gguf/ple.go.", "read_file", map[string]string{"path": "internal/gguf/ple.go"}, map[string]int{"start_line": 42, "end_line": 99}, nil, []string{"path", "start_line", "end_line"}},
		{"tc_en_27", "en", "In internal/oracle/forward.go, replace `const rowBytes = 90` with `rowBytes := m.pleRowBytes`.", "edit_file", map[string]string{"path": "internal/oracle/forward.go", "old_str": "const rowBytes = 90", "new_str": "rowBytes := m.pleRowBytes"}, nil, nil, []string{"path", "old_str", "new_str"}},
		{"tc_en_28", "en", "Case-insensitively search `cmd/` for `shard3`.", "grep_search", map[string]string{"path": "cmd/", "pattern": "shard3"}, nil, map[string]bool{"case_sensitive": false}, []string{"path", "pattern"}},
		{"tc_en_29", "en", "Write `OK` into `health/check.txt` without overwriting existing files.", "write_file", map[string]string{"path": "health/check.txt", "content": "OK"}, nil, map[string]bool{"overwrite": false}, []string{"path", "content"}},
		{"tc_en_30", "en", "Run `go vet ./...` in `/home/dev/proj` with a 60 second timeout.", "run_command", map[string]string{"cmd": "go vet ./...", "cwd": "/home/dev/proj"}, map[string]int{"timeout_sec": 60}, nil, []string{"cmd", "cwd", "timeout_sec"}},

		// --- 30 Japanese Tool Calling tasks ---
		{"tc_ja_01", "ja", "internal/engine/engine.go の 540 行目から 620 行目までを読んでください。", "read_file", map[string]string{"path": "internal/engine/engine.go"}, map[string]int{"start_line": 540, "end_line": 620}, nil, []string{"path", "start_line", "end_line"}},
		{"tc_ja_02", "ja", "README.md の 1 行目から 50 行目を表示してください。", "read_file", map[string]string{"path": "README.md"}, map[string]int{"start_line": 1, "end_line": 50}, nil, []string{"path", "start_line", "end_line"}},
		{"tc_ja_03", "ja", "internal/vk/vk_loader.c の 100 行目から 180 行目を読み込んでください。", "read_file", map[string]string{"path": "internal/vk/vk_loader.c"}, map[string]int{"start_line": 100, "end_line": 180}, nil, []string{"path", "start_line", "end_line"}},
		{"tc_ja_04", "ja", "cmd/sinference/serve.go の `-shard3` を `-ple` に置換してください。", "edit_file", map[string]string{"path": "cmd/sinference/serve.go", "old_str": "-shard3", "new_str": "-ple"}, nil, nil, []string{"path", "old_str", "new_str"}},
		{"tc_ja_05", "ja", "internal/server/http.go の `maxRetries = 3` を `maxRetries = 5` に書き換えてください。", "edit_file", map[string]string{"path": "internal/server/http.go", "old_str": "maxRetries = 3", "new_str": "maxRetries = 5"}, nil, nil, []string{"path", "old_str", "new_str"}},
		{"tc_ja_06", "ja", "Makefile の `GOFLAGS=-v` を `GOFLAGS=-race` に変更してください。", "edit_file", map[string]string{"path": "Makefile", "old_str": "GOFLAGS=-v", "new_str": "GOFLAGS=-race"}, nil, nil, []string{"path", "old_str", "new_str"}},
		{"tc_ja_07", "ja", "docs/notes.md に `初期メモ` という内容で新規作成してください（既存ファイルは上書きしない）。", "write_file", map[string]string{"path": "docs/notes.md", "content": "初期メモ"}, nil, map[string]bool{"overwrite": false}, []string{"path", "content"}},
		{"tc_ja_08", "ja", "status.json に `{\"ok\":true}` を上書き許可で書き出してください。", "write_file", map[string]string{"path": "status.json", "content": `{"ok":true}`}, nil, map[string]bool{"overwrite": true}, []string{"path", "content"}},
		{"tc_ja_09", "ja", "build/tag.txt に `rc1` を上書きして保存してください。", "write_file", map[string]string{"path": "build/tag.txt", "content": "rc1"}, nil, map[string]bool{"overwrite": true}, []string{"path", "content"}},
		{"tc_ja_10", "ja", "internal/engine 配下で大文字小文字を区別して `ValidatePLETensor` を検索してください。", "grep_search", map[string]string{"path": "internal/engine", "pattern": "ValidatePLETensor"}, nil, map[string]bool{"case_sensitive": true}, []string{"path", "pattern"}},
		{"tc_ja_11", "ja", "internal/ 配下で大文字小文字を区別せず `per_layer_token_embd` を検索してください。", "grep_search", map[string]string{"path": "internal/", "pattern": "per_layer_token_embd"}, nil, map[string]bool{"case_sensitive": false}, []string{"path", "pattern"}},
		{"tc_ja_12", "ja", "cmd/sinference で大文字小文字を区別して `runOracle` を検索してください。", "grep_search", map[string]string{"path": "cmd/sinference", "pattern": "runOracle"}, nil, map[string]bool{"case_sensitive": true}, []string{"path", "pattern"}},
		{"tc_ja_13", "ja", "作業ディレクトリ `/home/user/sinference` で `go build ./cmd/sinference` をタイムアウト 90 秒で実行してください。", "run_command", map[string]string{"cmd": "go build ./cmd/sinference", "cwd": "/home/user/sinference"}, map[string]int{"timeout_sec": 90}, nil, []string{"cmd", "cwd", "timeout_sec"}},
		{"tc_ja_14", "ja", "`/srv/app` ディレクトリで `ls -la` をタイムアウト 10 秒で実行してください。", "run_command", map[string]string{"cmd": "ls -la", "cwd": "/srv/app"}, map[string]int{"timeout_sec": 10}, nil, []string{"cmd", "cwd", "timeout_sec"}},
		{"tc_ja_15", "ja", "`/tmp/work` で `python3 bench.py` をタイムアウト 300 秒で実行してください。", "run_command", map[string]string{"cmd": "python3 bench.py", "cwd": "/tmp/work"}, map[string]int{"timeout_sec": 300}, nil, []string{"cmd", "cwd", "timeout_sec"}},
		{"tc_ja_16", "ja", "データベース `orders_ro` に対して読み取り専用で `SELECT * FROM orders LIMIT 5` を実行してください。", "sql_query", map[string]string{"database": "orders_ro", "query": "SELECT * FROM orders LIMIT 5"}, nil, map[string]bool{"read_only": true}, []string{"database", "query"}},
		{"tc_ja_17", "ja", "データベース `inventory_rw` に対して書き込み許可（read_only=false）で `UPDATE items SET stock = 0 WHERE id = 7` を実行してください。", "sql_query", map[string]string{"database": "inventory_rw", "query": "UPDATE items SET stock = 0 WHERE id = 7"}, nil, map[string]bool{"read_only": false}, []string{"database", "query"}},
		{"tc_ja_18", "ja", "データベース `metrics` に対して読み取り専用で `SELECT max(latency_ms) FROM requests` を実行してください。", "sql_query", map[string]string{"database": "metrics", "query": "SELECT max(latency_ms) FROM requests"}, nil, map[string]bool{"read_only": true}, []string{"database", "query"}},
		{"tc_ja_19", "ja", "`http://127.0.0.1:8080/health` にタイムアウト 3 秒で GET リクエストを送ってください。", "http_request", map[string]string{"method": "GET", "url": "http://127.0.0.1:8080/health"}, map[string]int{"timeout_sec": 3}, nil, []string{"method", "url", "timeout_sec"}},
		{"tc_ja_20", "ja", "`http://127.0.0.1:8080/v1/unload` にタイムアウト 20 秒で POST リクエストを送ってください。", "http_request", map[string]string{"method": "POST", "url": "http://127.0.0.1:8080/v1/unload"}, map[string]int{"timeout_sec": 20}, nil, []string{"method", "url", "timeout_sec"}},
		{"tc_ja_21", "ja", "`https://api.internal/items/42` にタイムアウト 15 秒で DELETE リクエストを送ってください。", "http_request", map[string]string{"method": "DELETE", "url": "https://api.internal/items/42"}, map[string]int{"timeout_sec": 15}, nil, []string{"method", "url", "timeout_sec"}},
		{"tc_ja_22", "ja", "`https://api.internal/settings` にタイムアウト 12 秒で PUT リクエストを送ってください。", "http_request", map[string]string{"method": "PUT", "url": "https://api.internal/settings"}, map[string]int{"timeout_sec": 12}, nil, []string{"method", "url", "timeout_sec"}},
		{"tc_ja_23", "ja", "リポジトリ `/home/dev/sinference` の `main` ブランチから最新 10 件のコミット履歴を取得してください。", "git_log", map[string]string{"repo_path": "/home/dev/sinference", "branch": "main"}, map[string]int{"max_count": 10}, nil, []string{"repo_path", "max_count", "branch"}},
		{"tc_ja_24", "ja", "リポジトリ `/var/repos/web` の `staging` ブランチの最新 25 コミットを確認してください。", "git_log", map[string]string{"repo_path": "/var/repos/web", "branch": "staging"}, map[string]int{"max_count": 25}, nil, []string{"repo_path", "max_count", "branch"}},
		{"tc_ja_25", "ja", "リポジトリ `/opt/ml` の `exp-ple` ブランチから直近 7 件のログを取得してください。", "git_log", map[string]string{"repo_path": "/opt/ml", "branch": "exp-ple"}, map[string]int{"max_count": 7}, nil, []string{"repo_path", "max_count", "branch"}},
		{"tc_ja_26", "ja", "internal/iouring/ple_compact.go の 15 行目から 75 行目を読んでください。", "read_file", map[string]string{"path": "internal/iouring/ple_compact.go"}, map[string]int{"start_line": 15, "end_line": 75}, nil, []string{"path", "start_line", "end_line"}},
		{"tc_ja_27", "ja", "internal/testutil/models.go の `func Shard3()` を `func PLE()` に置換してください。", "edit_file", map[string]string{"path": "internal/testutil/models.go", "old_str": "func Shard3()", "new_str": "func PLE()"}, nil, nil, []string{"path", "old_str", "new_str"}},
		{"tc_ja_28", "ja", "internal/quant で大文字小文字を区別せず `iq4_nl` を検索してください。", "grep_search", map[string]string{"path": "internal/quant", "pattern": "iq4_nl"}, nil, map[string]bool{"case_sensitive": false}, []string{"path", "pattern"}},
		{"tc_ja_29", "ja", "reports/summary.txt に `done` を上書き不可で書き込んでください。", "write_file", map[string]string{"path": "reports/summary.txt", "content": "done"}, nil, map[string]bool{"overwrite": false}, []string{"path", "content"}},
		{"tc_ja_30", "ja", "`/home/dev/sinference` で `go test ./internal/gguf` をタイムアウト 30 秒で実行してください。", "run_command", map[string]string{"cmd": "go test ./internal/gguf", "cwd": "/home/dev/sinference"}, map[string]int{"timeout_sec": 30}, nil, []string{"cmd", "cwd", "timeout_sec"}},
	}
}

func step2CodeTasks() []pleCodeTask {
	return []pleCodeTask{
		{"code_01", "Write a Python function `two_sum(nums: list[int], target: int) -> list[int]` returning the two 0-based indices (in ascending order) whose values sum to target. Assume exactly one solution exists and you cannot use the same element twice.", "two_sum", `assert two_sum([2,7,11,15], 9) == [0,1]
assert two_sum([3,2,4], 6) == [1,2]
assert two_sum([3,3], 6) == [0,1]
assert two_sum([-5, 10, 3, 2], -3) == [0,3]`},
		{"code_02", "Write a Python function `is_valid_brackets(s: str) -> bool` that checks if a string containing `()[]{}` (and possibly other characters to ignore) has properly balanced and nested brackets.", "is_valid_brackets", `assert is_valid_brackets("()[]{}") is True
assert is_valid_brackets("([{}])") is True
assert is_valid_brackets("(]") is False
assert is_valid_brackets("([)]") is False
assert is_valid_brackets("a+(b*[c-{d/e}])") is True
assert is_valid_brackets("(((") is False`},
		{"code_03", "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges all overlapping or touching intervals `[start, end]` and returns them sorted by start.", "merge_intervals", `assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]
assert merge_intervals([[1,4],[4,5]]) == [[1,5]]
assert merge_intervals([[5,7],[1,2],[2,6]]) == [[1,7]]
assert merge_intervals([]) == []`},
		{"code_04", "Write a Python function `rle_encode(s: str) -> str` that performs run-length encoding: consecutive identical characters are replaced by `<char><count>` (e.g. `'aaabbc' -> 'a3b2c1'`, `'' -> ''`).", "rle_encode", `assert rle_encode("aaabbc") == "a3b2c1"
assert rle_encode("") == ""
assert rle_encode("abcd") == "a1b1c1d1"
assert rle_encode("zzzzz") == "z5"`},
		{"code_05", "Write a Python function `rle_decode(s: str) -> str` that decodes `<char><positive_int>` run-length encoded strings (counts may have multiple digits, e.g., `'a12b2' -> 'aaaaaaaaaaaabb'`).", "rle_decode", `assert rle_decode("a3b2c1") == "aaabbc"
assert rle_decode("a12b2") == "a"*12 + "bb"
assert rle_decode("") == ""
assert rle_decode("x1y10") == "x" + "y"*10`},
		{"code_06", "Write a Python function `longest_unique_substring(s: str) -> int` returning the length of the longest substring without repeating characters.", "longest_unique_substring", `assert longest_unique_substring("abcabcbb") == 3
assert longest_unique_substring("bbbbb") == 1
assert longest_unique_substring("pwwkew") == 3
assert longest_unique_substring("") == 0
assert longest_unique_substring("dvdf") == 3`},
		{"code_07", "Write a Python function `max_subarray_sum(nums: list[int]) -> int` returning the maximum sum of any non-empty contiguous subarray (handles all-negative arrays).", "max_subarray_sum", `assert max_subarray_sum([-2,1,-3,4,-1,2,1,-5,4]) == 6
assert max_subarray_sum([1]) == 1
assert max_subarray_sum([-5,-2,-8]) == -2
assert max_subarray_sum([5,4,-1,7,8]) == 23`},
		{"code_08", "Write a Python function `coin_change_min(coins: list[int], amount: int) -> int` returning the fewest number of coins needed to make `amount`, or `-1` if impossible.", "coin_change_min", `assert coin_change_min([1,2,5], 11) == 3
assert coin_change_min([2], 3) == -1
assert coin_change_min([1], 0) == 0
assert coin_change_min([1,3,4], 6) == 2`},
		{"code_09", "Write a Python function `edit_distance(a: str, b: str) -> int` returning the Levenshtein edit distance (insert, delete, substitute each cost 1).", "edit_distance", `assert edit_distance("horse", "ros") == 3
assert edit_distance("intention", "execution") == 5
assert edit_distance("", "abc") == 3
assert edit_distance("abc", "abc") == 0`},
		{"code_10", "Write a Python function `lcs_length(a: str, b: str) -> int` returning the length of the longest common subsequence of strings `a` and `b`.", "lcs_length", `assert lcs_length("abcde", "ace") == 3
assert lcs_length("abc", "def") == 0
assert lcs_length("aggtab", "gxtxayb") == 4
assert lcs_length("", "xyz") == 0`},
		{"code_11", "Write a Python function `prime_factors(n: int) -> list[int]` returning the sorted list of prime factors of integer `n >= 2` with multiplicity (e.g., `12 -> [2, 2, 3]`).", "prime_factors", `assert prime_factors(12) == [2,2,3]
assert prime_factors(13) == [13]
assert prime_factors(360) == [2,2,2,3,3,5]
assert prime_factors(2) == [2]`},
		{"code_12", "Write a Python function `sieve_primes(n: int) -> list[int]` returning all prime numbers <= `n` in ascending order.", "sieve_primes", `assert sieve_primes(10) == [2,3,5,7]
assert sieve_primes(2) == [2]
assert sieve_primes(1) == []
assert len(sieve_primes(100)) == 25`},
		{"code_13", "Write a Python function `rotate_matrix_90(mat: list[list[int]]) -> list[list[int]]` that returns a new matrix rotated 90 degrees clockwise (works for rectangular m x n matrices as well as square matrices).", "rotate_matrix_90", `assert rotate_matrix_90([[1,2,3],[4,5,6],[7,8,9]]) == [[7,4,1],[8,5,2],[9,6,3]]
assert rotate_matrix_90([[1,2,3],[4,5,6]]) == [[4,1],[5,2],[6,3]]
assert rotate_matrix_90([[1]]) == [[1]]`},
		{"code_14", "Write a Python function `spiral_order(mat: list[list[int]]) -> list[int]` returning all elements of an m x n matrix in clockwise spiral order.", "spiral_order", `assert spiral_order([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,3,6,9,8,7,4,5]
assert spiral_order([[1,2,3,4],[5,6,7,8],[9,10,11,12]]) == [1,2,3,4,8,12,11,10,9,5,6,7]
assert spiral_order([]) == []
assert spiral_order([[42]]) == [42]`},
		{"code_15", "Write a Python function `topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]` where nodes are `0..n-1` and each `(u, v)` means `u` before `v`. Return the lexicographically smallest topological ordering, or `[]` if a cycle exists.", "topo_sort", `assert topo_sort(4, [(0,1),(0,2),(1,3),(2,3)]) == [0,1,2,3]
assert topo_sort(3, [(2,0),(1,0)]) == [1,2,0]
assert topo_sort(2, [(0,1),(1,0)]) == []
assert topo_sort(3, []) == [0,1,2]`},
		{"code_16", "Write a Python function `shortest_path_unweighted(n: int, edges: list[tuple[int, int]], src: int, dst: int) -> int` for an undirected graph with nodes `0..n-1`. Return minimum edge count from `src` to `dst`, or `-1` if unreachable.", "shortest_path_unweighted", `assert shortest_path_unweighted(5, [(0,1),(1,2),(2,4),(0,3),(3,4)], 0, 4) == 2
assert shortest_path_unweighted(4, [(0,1),(2,3)], 0, 3) == -1
assert shortest_path_unweighted(3, [], 1, 1) == 0`},
		{"code_17", "Write a Python function `eval_rpn(tokens: list[str]) -> int` evaluating Reverse Polish Notation with `+`, `-`, `*`, `/` where division truncates toward zero (like C/Python `int(a/b)`).", "eval_rpn", `assert eval_rpn(["2","1","+","3","*"]) == 9
assert eval_rpn(["4","13","5","/","+"]) == 6
assert eval_rpn(["10","6","9","3","+","-11","*","/","*","17","+","5","+"]) == 22
assert eval_rpn(["-7","2","/"]) == -3`},
		{"code_18", "Write a Python function `eval_expr(s: str) -> int` evaluating an arithmetic expression with non-negative integers, `+`, `-`, `*`, `/` (truncating toward zero), parentheses `()`, and spaces. Do not use `eval()`.", "eval_expr", `assert eval_expr("3 + 2 * 2") == 7
assert eval_expr(" (1 + 2) * (3 + 4) - 5 ") == 16
assert eval_expr("14 - 3 / 2") == 13
assert eval_expr("2*(5+5*2)/3+(6/2+8)") == 21`},
		{"code_19", "Write a Python function `group_anagrams(words: list[str]) -> list[list[str]]` that groups anagrams together. Sort each group alphabetically, and sort the outer list by the first element of each group.", "group_anagrams", `assert group_anagrams(["eat","tea","tan","ate","nat","bat"]) == [["ate","eat","tea"],["bat"],["nat","tan"]]
assert group_anagrams([""]) == [[""]]
assert group_anagrams([]) == []`},
		{"code_20", "Write a Python function `top_k_frequent(nums: list[int], k: int) -> list[int]` returning the `k` most frequent elements, breaking ties by smaller integer value first.", "top_k_frequent", `assert top_k_frequent([1,1,1,2,2,3], 2) == [1,2]
assert top_k_frequent([4,4,2,2,1,1], 2) == [1,2]
assert top_k_frequent([5], 1) == [5]`},
		{"code_21", "Write a Python function `binary_search_first(nums: list[int], target: int) -> int` returning the leftmost index of `target` in sorted `nums`, or `-1` if absent.", "binary_search_first", `assert binary_search_first([1,2,2,2,3,4], 2) == 1
assert binary_search_first([1,2,3], 4) == -1
assert binary_search_first([], 1) == -1
assert binary_search_first([2,2,2], 2) == 0`},
		{"code_22", "Write a Python function `search_rotated(nums: list[int], target: int) -> int` returning the index of `target` in a strictly increasing array rotated at an unknown pivot, or `-1` if not found.", "search_rotated", `assert search_rotated([4,5,6,7,0,1,2], 0) == 4
assert search_rotated([4,5,6,7,0,1,2], 3) == -1
assert search_rotated([1], 1) == 0
assert search_rotated([3,1], 1) == 1`},
		{"code_23", "Write a Python function `flatten_nested(xs: list) -> list` that recursively flattens arbitrarily nested lists (preserving other types like int/str/tuple as leaves).", "flatten_nested", `assert flatten_nested([1,[2,[3,4],5],[[6]]]) == [1,2,3,4,5,6]
assert flatten_nested([]) == []
assert flatten_nested([[],[[]],[1,(2,3)]]) == [1,(2,3)]`},
		{"code_24", "Write a Python function `roman_to_int(s: str) -> int` converting a valid Roman numeral string (1..3999) to an integer.", "roman_to_int", `assert roman_to_int("III") == 3
assert roman_to_int("LVIII") == 58
assert roman_to_int("MCMXCIV") == 1994
assert roman_to_int("CDXLIV") == 444`},
		{"code_25", "Write a Python function `int_to_roman(n: int) -> str` converting an integer `1 <= n <= 3999` to a Roman numeral.", "int_to_roman", `assert int_to_roman(3) == "III"
assert int_to_roman(58) == "LVIII"
assert int_to_roman(1994) == "MCMXCIV"
assert int_to_roman(444) == "CDXLIV"`},
		{"code_26", "Write a Python function `longest_palindromic_substring(s: str) -> str` returning the longest palindromic substring of `s` (if tied, return the earliest occurring one).", "longest_palindromic_substring", `assert longest_palindromic_substring("babad") == "bab"
assert longest_palindromic_substring("cbbd") == "bb"
assert longest_palindromic_substring("a") == "a"
assert longest_palindromic_substring("racecarxyz") == "racecar"`},
		{"code_27", "Write a Python function `kth_largest(nums: list[int], k: int) -> int` returning the k-th largest element (1-indexed, duplicates count separately).", "kth_largest", `assert kth_largest([3,2,1,5,6,4], 2) == 5
assert kth_largest([3,2,3,1,2,4,5,5,6], 4) == 4
assert kth_largest([-1,-5,0], 1) == 0`},
		{"code_28", "Write a Python function `parse_csv_line(line: str) -> list[str]` that parses a single CSV line handling double-quoted fields, commas inside quotes, and escaped double quotes `\"\"` inside quoted fields.", "parse_csv_line", `assert parse_csv_line('a,b,c') == ['a','b','c']
assert parse_csv_line('a,"b,c",d') == ['a','b,c','d']
assert parse_csv_line('"he said ""hi""",42,') == ['he said "hi"','42','']
assert parse_csv_line('') == ['']`},
		{"code_29", "Write a Python function `lru_simulate(capacity: int, ops: list[tuple]) -> list[int]` simulating an LRU cache where ops are `('get', key)` (appends value or `-1` to output) and `('put', key, val)` (inserts/updates, evicting least recently used when over capacity).", "lru_simulate", `assert lru_simulate(2, [('put',1,1),('put',2,2),('get',1),('put',3,3),('get',2),('put',4,4),('get',1),('get',3),('get',4)]) == [1,-1,-1,3,4]
assert lru_simulate(1, [('put',1,10),('put',1,20),('get',1),('put',2,30),('get',1),('get',2)]) == [20,-1,30]`},
		{"code_30", "Write a Python function `min_window_substring(s: str, t: str) -> str` returning the shortest substring of `s` containing all characters of `t` (including multiplicity), or `''` if none exists.", "min_window_substring", `assert min_window_substring("ADOBECODEBANC", "ABC") == "BANC"
assert min_window_substring("a", "a") == "a"
assert min_window_substring("a", "aa") == ""
assert min_window_substring("ab", "b") == "b"`},
		{"code_31", "Write a Python function `num_islands(grid: list[list[str]]) -> int` counting connected components of `'1'` (4-directional adjacency) in a 2D grid of `'0'` and `'1'` without mutating the input grid.", "num_islands", `g = [["1","1","0","0"],["1","0","0","1"],["0","0","1","1"]]
assert num_islands(g) == 2
assert g[0][0] == "1"
assert num_islands([]) == 0
assert num_islands([["0","0"]]) == 0`},
		{"code_32", "Write a Python function `word_break(s: str, word_dict: list[str]) -> bool` returning True iff `s` can be segmented into a sequence of one or more dictionary words.", "word_break", `assert word_break("leetcode", ["leet","code"]) is True
assert word_break("applepenapple", ["apple","pen"]) is True
assert word_break("catsandog", ["cats","dog","sand","and","cat"]) is False
assert word_break("aaaaaaa", ["aaa","aaaa"]) is True`},
		{"code_33", "Write a Python function `lis_length(nums: list[int]) -> int` returning the length of the longest strictly increasing subsequence in O(n log n) or O(n^2) time.", "lis_length", `assert lis_length([10,9,2,5,3,7,101,18]) == 4
assert lis_length([0,1,0,3,2,3]) == 4
assert lis_length([7,7,7,7]) == 1
assert lis_length([]) == 0`},
		{"code_34", "Write a Python function `product_except_self(nums: list[int]) -> list[int]` returning an array where `out[i]` is the product of all elements except `nums[i]` without using division.", "product_except_self", `assert product_except_self([1,2,3,4]) == [24,12,8,6]
assert product_except_self([-1,1,0,-3,3]) == [0,0,9,0,0]
assert product_except_self([0,0,5]) == [0,0,0]`},
		{"code_35", "Write a Python function `trapping_rain_water(height: list[int]) -> int` computing how much water can be trapped after raining given non-negative bar heights.", "trapping_rain_water", `assert trapping_rain_water([0,1,0,2,1,0,1,3,2,1,2,1]) == 6
assert trapping_rain_water([4,2,0,3,2,5]) == 9
assert trapping_rain_water([]) == 0
assert trapping_rain_water([1,2,3]) == 0`},
		{"code_36", "Write a Python function `simplify_unix_path(path: str) -> str` converting an absolute Unix path (with `.`, `..`, multiple `/`) into its canonical path.", "simplify_unix_path", `assert simplify_unix_path("/home/") == "/home"
assert simplify_unix_path("/../") == "/"
assert simplify_unix_path("/home//foo/") == "/home/foo"
assert simplify_unix_path("/a/./b/../../c/") == "/c"`},
		{"code_37", "Write a Python function `dijkstra_shortest(n: int, edges: list[tuple[int, int, int]], src: int, dst: int) -> int` on a directed graph with non-negative weights `(u, v, w)` and nodes `0..n-1`. Return shortest distance or `-1`.", "dijkstra_shortest", `assert dijkstra_shortest(4, [(0,1,1),(1,2,2),(0,2,5),(2,3,1)], 0, 3) == 4
assert dijkstra_shortest(3, [(0,1,4)], 0, 2) == -1
assert dijkstra_shortest(2, [(0,1,7)], 0, 0) == 0`},
		{"code_38", "Write a Python function `decode_nested_string(s: str) -> str` decoding patterns like `3[a2[c]] -> accaccacc` (counts may have multiple digits).", "decode_nested_string", `assert decode_nested_string("3[a]2[bc]") == "aaabcbc"
assert decode_nested_string("3[a2[c]]") == "accaccacc"
assert decode_nested_string("2[abc]3[cd]ef") == "abcabccdcdcdef"
assert decode_nested_string("10[a]") == "aaaaaaaaaa"`},
		{"code_39", "Write a Python function `sliding_window_max(nums: list[int], k: int) -> list[int]` returning the maximum value in each contiguous window of size `k`.", "sliding_window_max", `assert sliding_window_max([1,3,-1,-3,5,3,6,7], 3) == [3,3,5,5,6,7]
assert sliding_window_max([1], 1) == [1]
assert sliding_window_max([9,8,7,6], 2) == [9,8,7]`},
		{"code_40", "Write a Python function `count_subarrays_sum_k(nums: list[int], k: int) -> int` returning the total number of contiguous subarrays whose sum equals `k` (elements may be negative or zero).", "count_subarrays_sum_k", `assert count_subarrays_sum_k([1,1,1], 2) == 2
assert count_subarrays_sum_k([1,2,3], 3) == 2
assert count_subarrays_sum_k([1,-1,0], 0) == 3
assert count_subarrays_sum_k([-1,-1,1], 0) == 1`},
	}
}

func step3BlindABPrompts() []pleABPrompt {
	return []pleABPrompt{
		// Japanese explanations & technical Q&A (12)
		{"ab_01", "ja_explain", "Linux の O_DIRECT と io_uring を組み合わせて NVMe SSD からランダムリードするとき、通常の page cache 経由の read() と比べて何がメリットで、どんな注意点（アライメント等）があるか簡潔に解説してください。"},
		{"ab_02", "ja_explain", "PostgreSQL の MVCC（多版同時実行制御）の仕組みと、VACUUM / Autovacuum が必要になる理由をわかりやすく説明してください。"},
		{"ab_03", "ja_explain", "Go 言語で `sync.Mutex` とチャネル（channel）をどう使い分けるべきか、実務的な判断基準を挙げて解説してください。"},
		{"ab_04", "ja_explain", "GPU の行列積計算で共有メモリ（LDS / Shared Memory）タイリングとレジスタブロッキングが効く理由を、メモリ帯域と算術強度の観点から説明してください。"},
		{"ab_05", "ja_explain", "HTTP/2 の Head-of-Line Blocking と HTTP/3 (QUIC) がそれをどう解決しているか、TCP 層とストリーム層の違いを踏まえて解説してください。"},
		{"ab_06", "ja_explain", "TLS 1.3 が TLS 1.2 と比べてハンドシェイクの往復回数（RTT）をどう削減し、セキュリティ面で何を廃止したのか整理してください。"},
		{"ab_07", "ja_explain", "LLM の投機デコード（Speculative Decoding / MTP）において、出力品質（確率分布）が理論上劣化しない仕組みを簡潔に説明してください。"},
		{"ab_08", "ja_explain", "日本の平安時代の摂関政治と院政の違いを、権力基盤と歴史的背景の観点からわかりやすく比較してください。"},
		{"ab_09", "ja_explain", "B-tree インデックスと LSM-tree（Log-Structured Merge-tree）の書き込み・読み込み・空間増幅（Write/Read/Space Amplification）のトレードオフを比較してください。"},
		{"ab_10", "ja_explain", "CPU の分岐予測ミス（Branch Misprediction）がなぜ大きなペナルティを生むのか、パイプラインと投機実行の仕組みから説明してください。"},
		{"ab_11", "ja_explain", "Kubernetes で Pod が OOMKilled (Exit Code 137) になったときの一般的な調査手順と、Go アプリにおける `GOMEMLIMIT` の役割を解説してください。"},
		{"ab_12", "ja_explain", "量子化（INT8 / 4-bit / 2-bit）でグループ単位（per-group）スケールを使う理由と、外れ値（outlier）が精度劣化を引き起こすメカニズムを説明してください。"},

		// Code review & debugging (12)
		{"ab_13", "code_review", "次の Go コードのバグ・競合状態・改善点を指摘し、修正案を示してください:\n```go\nfunc fetchAll(urls []string) []string {\n    var res []string\n    var wg sync.WaitGroup\n    for _, u := range urls {\n        wg.Add(1)\n        go func() {\n            defer wg.Done()\n            resp, err := http.Get(u)\n            if err != nil { return }\n            body, _ := io.ReadAll(resp.Body)\n            res = append(res, string(body))\n        }()\n    }\n    wg.Wait()\n    return res\n}\n```"},
		{"ab_14", "code_review", "次の SQL クエリが数百万行の `orders` テーブルで非常に遅い理由と、高速化のためのインデックス設計・書き換え案を提示してください:\n```sql\nSELECT * FROM orders WHERE YEAR(created_at) = 2026 AND LOWER(status) = 'paid' ORDER BY id DESC LIMIT 50 OFFSET 50000;\n```"},
		{"ab_15", "code_review", "次の Python コードの問題点をすべて指摘し、安全な修正版を書いてください:\n```python\ndef add_item(item, bucket=[]):\n    bucket.append(item)\n    return bucket\n\ndef load_config(path):\n    return eval(open(path).read())\n```"},
		{"ab_16", "code_review", "次の Go HTTP ハンドラに潜むセキュリティ脆弱性とリソースリークを指摘してください:\n```go\nfunc download(w http.ResponseWriter, r *http.Request) {\n    name := r.URL.Query().Get(\"file\")\n    f, err := os.Open(\"/var/data/\" + name)\n    if err != nil { http.Error(w, err.Error(), 500); return }\n    io.Copy(w, f)\n}\n```"},
		{"ab_17", "code_review", "Review this C function for undefined behavior and memory safety issues:\n```c\nchar *join_paths(const char *a, const char *b) {\n    char buf[256];\n    strcpy(buf, a);\n    strcat(buf, \"/\");\n    strcat(buf, b);\n    return buf;\n}\n```"},
		{"ab_18", "code_review", "Review this Go context cancellation pattern and explain the subtle leak:\n```go\nfunc process(ctx context.Context, ch <-chan int) int {\n    ctx, _ = context.WithTimeout(ctx, 5*time.Second)\n    for {\n        select {\n        case v := <-ch:\n            return v\n        case <-ctx.Done():\n            return -1\n        }\n    }\n}\n```"},
		{"ab_19", "code_review", "次の Rust コードがコンパイルエラーになる理由と、イディオマティックな修正方法を説明してください:\n```rust\nfn first_word(s: &String) -> &str {\n    let bytes = s.as_bytes();\n    for (i, &item) in bytes.iter().enumerate() {\n        if item == b' ' { return &s[0..i]; }\n    }\n    &s[..]\n}\nfn main() {\n    let mut s = String::from(\"hello world\");\n    let word = first_word(&s);\n    s.clear();\n    println!(\"{}\", word);\n}\n```"},
		{"ab_20", "code_review", "Explain why this SQL transaction can deadlock under concurrent transfers and how to fix it:\n```sql\nBEGIN;\nUPDATE accounts SET balance = balance - 100 WHERE id = $from;\nUPDATE accounts SET balance = balance + 100 WHERE id = $to;\nCOMMIT;\n```"},
		{"ab_21", "code_review", "次の JavaScript/TypeScript の非同期処理の問題点を指摘して修正してください:\n```ts\nasync function saveAll(items: Item[]) {\n  items.forEach(async (item) => {\n    await db.save(item);\n  });\n  console.log(\"all saved\");\n}\n```"},
		{"ab_22", "code_review", "Identify the subtle bug in this Go slice manipulation function:\n```go\nfunc appendTag(base []string, tag string) []string {\n    return append(base, tag)\n}\n// Caller passes a subslice `s[:2]` where cap(s) == 4 to two goroutines\n```"},
		{"ab_23", "code_review", "Review this Dockerfile for image size, layer caching, and security best practices:\n```dockerfile\nFROM ubuntu:latest\nCOPY . /app\nWORKDIR /app\nRUN apt-get update && apt-get install -y python3 python3-pip\nRUN pip install -r requirements.txt\nCMD [\"python3\", \"server.py\"]\n```"},
		{"ab_24", "code_review", "Explain what goes wrong when using `float64` for financial currency calculations in Go/Python and describe two concrete alternatives."},

		// Technical research, architecture & concise practical advice (12)
		{"ab_25", "tech_research", "Compare Vulkan `VkEvent`, `VkFence`, and timeline `VkSemaphore` for host-to-GPU and GPU-to-GPU synchronization in a low-latency compute engine."},
		{"ab_26", "tech_research", "Explain the difference between RoPE (Rotary Position Embedding) and YaRN context extension, and why naive linear scaling degrades high-frequency positional resolution."},
		{"ab_27", "tech_research", "In a Mixture-of-Experts (MoE) LLM with 512 experts and top-10 routing per token, why is single-token decode memory-bandwidth bound while long-prompt prefill becomes compute bound?"},
		{"ab_28", "tech_research", "Compare `mmap` vs `O_DIRECT` + `io_uring` for reading 50 GB+ model weight tables on a 64 GiB RAM Linux workstation running desktop apps."},
		{"ab_29", "tech_research", "Explain the CAP theorem and PACELC theorem concisely with concrete examples (e.g., Cassandra vs Spanner/CockroachDB)."},
		{"ab_30", "tech_research", "What are the practical trade-offs between gRPC (Protobuf over HTTP/2) and REST (JSON over HTTP/1.1 or HTTP/2) for internal microservices vs public APIs?"},
		{"ab_31", "chat_advice", "Git リポジトリで巨大なバイナリファイルをうっかり過去のコミットに含めてしまい、まだ誰にも共有していないローカル環境で履歴から完全に消したい場合、安全で確実な手順を教えてください。"},
		{"ab_32", "chat_advice", "ベンチマークで改善したはずの最適化が本番ワークロードでは遅くなったとき、どのような手順でプロファイリングと原因切り分けを行うべきか実務的なチェックリストを作ってください。"},
		{"ab_33", "chat_advice", "オープンソースの MIT ライセンスのプロジェクトに、別の MIT ライセンスのプロジェクト由来のコードブック表を組み込む場合、著作権表記や `THIRD_PARTY_NOTICES.md` で気を付けるべきポイントを整理してください。"},
		{"ab_34", "chat_advice", "技術ドキュメントの README を「初めてリポジトリを clone した人が迷わず動かせる」構成にするためのコツを 5 点に絞って提案してください。"},
		{"ab_35", "chat_advice", "A team's CI pipeline takes 25 minutes per PR and blocks developers. Propose a prioritized, high-ROI plan to cut median feedback time under 5 minutes."},
		{"ab_36", "chat_advice", "Explain how to design an unbiased blind A/B evaluation for comparing two LLM variants so that confirmation bias and position bias are eliminated."},
	}
}
