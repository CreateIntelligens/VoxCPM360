"""華語 → 台文（查表版 v7，2026-12-31）。convert(句, mode, domain, clear)：mode='multi' 只換兩字以上的詞，
'all' 連單字一起換；domain='hospital' 改用醫院問答用語；clear=True 套用合成時聽得比較清楚的固定說法。"""
# 查表邏輯沿用語料端交付的 v7，只改資料表的讀取位置；import 時就會載入資料表，
# 只能經由 gateway.taigi_convert 在需要時載入。
import json,re,math
import jieba as _jieba
jieba=_jieba.Tokenizer()   # 自己的斷詞器，不影響程式裡其他用 jieba 的地方
from gateway.zh2tw import table_path
with table_path().open(encoding='utf-8') as _f: S=json.load(_f)
CNT,NAER,TAI,CTX=S['cnt'],S['naer'],S['tai'],S['ctx']
# 格式不對要在載入時就失敗，否則目錄會說能用、實際合成時才退回原文
if not (isinstance(CNT,dict) and all(isinstance(t,dict) and all(isinstance(v,dict) for v in t.values()) for t in(NAER,TAI,CTX))): raise ValueError('對照表格式不對')
HAN=re.compile(r'^[\u4e00-\u9fff]+$')
WRITE={'kah':'佮','kap':'佮','和':'佮','tiàm':'踮','mih':'物','蕃薯':'番薯','作伙':'做伙','tsē':'濟','niâ':'爾爾'}   # 同一個詞的不同寫法統一
jieba.initialize()
# 「的」固定 50：測過的就是這個詞頻，改了會影響斷詞，要重測
for w in NAER: jieba.add_word(w,freq=50 if w=='的' else max(jieba.FREQ.get(w) or 0,50))
ROMAN={'bē':'袂','sńg':'耍'}   # 夾羅馬字的寫法，換得成常用漢字才用
LATIN=re.compile('[a-zà-ÿā-žḿńǹ\u0300-\u036f]',re.I)
# 看過表和訓練組句子後擋掉的：換了會變意思，或要改語序才對（沒有台語母語者審過）
BLOCK=set('嗎 幫 萬一 隻 就對 女人 身分 分手 儘管 老大 戴 那 玉 依 存 寧可 下來 下去 看來 早上 多少 緣分 難道 不然 一早 '
    '啊 效應 一點 能幹 不清楚 彼此 傍晚 一圈 '
    '預約 線上 比 傷口 異常 容易 粗糙 噁心 發作 反覆 控制 受損 攝取 有效 頭暈 關節炎 神經痛 尿酸 癒合 還是 得 帶 因 是否 對 崩塌 土石流 一線 一道 鍋子 伸港'.split())
END=re.compile('^(\\$|啊|呀|啦|喔|哦|嗎|呢|吧|耶|嘛)$')   # 後面沒有實詞，算句尾
FAMILY=re.compile('^(全家|家|家裡|爸|媽|爸爸|媽媽|爸媽|父母|阿公|阿嬤|爺爺|奶奶|哥哥|姊姊|弟弟|妹妹|老師|學校|公司|店|村|孩子|小孩|小孩子|兄弟|姊妹|夫妻|班|隊)')
PHRASE={'不能':'袂使','多少錢':'偌濟錢','拿著':'提著','謝謝':'多謝','說謝謝':'講多謝','怎麼會':'哪會','不只':'毋但','不只有':'毋但有','吃得下飯':'食會落飯','吃不下飯':'食袂落飯','說不通':'講袂通','行不通':'行袂通','想不通':'想袂通','下輩子':'後世人','上輩子':'頂世人'}   # 整組換，免得切錯
KEEP='六都 下降 六輕 要不要 飯後 飯前 饑餓感 飢餓感 饑餓 飢餓 神經痛 坐骨神經痛 第一次世界大戰 第二次世界大戰 十三點 一點半 二百五 半天 兩半 一個半小時 四週'.split()   # 整個詞不拆不換
for w in KEEP: jieba.add_word(w,freq=3000);BLOCK.add(w)
SUR=set('趙錢孫李周吳鄭王馮陳褚衛蔣沈韓楊朱秦許何呂施張孔曹嚴華金魏陶姜謝鄒柏竇章蘇潘葛范彭郎魯韋馬方任袁柳鮑史唐費薛雷賀湯滕羅郝安于傅卞齊康伍余顧孟黃穆蕭尹姚邵汪毛狄宋龐紀舒屈項祝董梁杜阮藍閔麻賈江童顏郭梅盛林刁鍾徐邱駱高夏蔡田胡凌霍虞萬柯管盧莫房裘丁鄧洪包左石崔龔程邢裴陸翁甄封儲段焦侯全班仰仲伊宮甘厲祖武符劉詹葉蒲賴卓池喬翟譚冉莊連巫游簡涂溫尤辜')
FUNC=set('的了是在不和跟與也都就很要有會能說講想來去到給把被讓又再還更最才只沒這那我你他她它嗎呢吧啊')
TITLE=re.compile('^(等|太太|院長|護理師|藥師|先生|小姐|女士|老師|教授|醫師|醫生|牧師|議員|總統|委員|同學|主任|校長|董事長|導演)')
def names(T):
    """姓＋一兩個單字＝人名，整段不換。名字含虛字（如「和」「不」）時，後面要是標點或稱謂才算。"""
    keep=set();i=0
    while i<len(T):
        n=0
        if T[i] in SUR and not (i and re.match('[一二三四五六七八九十兩幾每這那]$',T[i-1])):
            for k in(2,1):
                g=T[i+1:i+1+k];a=T[i+1+k] if i+1+k<len(T) else ''
                if len(g)<k or any(len(x)!=1 or not HAN.match(x) for x in g): continue
                f=any(x in FUNC for x in g);b=not a or TITLE.match(a)
                if (k==2 and g[0] not in FUNC and (b or not f)) or (k==1 and TITLE.match(a) and not f): n=k;break
        if n: keep.update(range(i,i+n+1))
        i+=n+1
    return keep
for w in PHRASE: jieba.add_word(w,freq=3000)
jieba.add_word('櫃檯',freq=3000)   # 不然「在櫃檯」會切成 在櫃／檯
# 醫療詞不換：表裡的說法常是別的病或別的意思（灌腸→煙腸、陣痛→做陣、膽固醇→血油）
MED=set('''突出 手腕 物理 彎曲 升高 糞便 大小便 復發 抑制 變形 高血脂 彈性 拉扯 徵兆 積水 高低 變色 末梢 臀部 水量 無名指 週末 筷子 動線 帳號 誘發 燒灼 灼熱 排泄 再發 心口 日常生活 繁多 與其 溶解 溫和 支撐 因此 上下 解 陰影 延長 妊娠 反彈 調味 合適 負荷 新月 打網 器具 內臟 逆轉 輕微 傾斜 縮放 及早 釋放 及時 滑鼠 不足 平順 靈活 氣性 不正 酵母 嘗試 旋轉 口氣不佳 些微 引導 情況 上班族 沉默 中老年人 偏頭痛 佝僂病 劑量 反胃 反骨 口腹 哮喘 哮喘病 夜尿 尿失禁 尿床 遺尿 後遺症 心悸 心絞痛 心肌梗塞 結膜炎 急性結膜炎 腹絞痛 絞痛 惡性腫瘤 支氣管炎 方劑 更換 染病 椎骨 灌腸 灌腸器 焦慮 燙傷 疾病 痊癒 痚喘 痰氣 瘀傷 直腸子 精神病 神經病 紅眼症 帶狀皰疹 帶狀泡疹 翻胃 肌肉 肺結核 胸口 胸次 脊椎骨 脫腸 腦溢血 腰椎 腸傷寒 腸胃 腹瀉 膽固醇 臥病 蛋白 蛋白質 蜂窩性組織炎 蜂窩組織炎 血崩 血液循環 血管 血脂肪 陣痛 視力模糊 隱隱作痛 注射 剖腹 剖腹生產 吐血 流產 月經 少 長期病 罹患'''.split())
for w in MED: jieba.add_word(w,freq=3000) if len(w)>1 and not jieba.FREQ.get(w) else None
BLOCK|=MED
MIN_TAI=3;MIN_SHARE=.5;K=.5
# 同一個說法的長短或量詞變體，票數要合起來算，不然每種都不到一半就不換了
VAR={'這麼':{'遮':'遮爾','遮爾仔':'遮爾','遐':'遐爾'},'那麼':{'遐':'遐爾'},'每次':{'逐改':'逐擺','逐遍':'逐擺'},'這次':{'這改':'這擺','這遍':'這擺'},'上次':{'頂改':'頂擺','頂遍':'頂擺'},'一次':{'一改':'一擺','一遍':'一擺'},'第一次':{'頭一改':'頭擺'},'以前':{'進前':'較早'},'很多':{'真濟':'足濟'},'慢慢':{'沓沓':'沓沓仔'}}
def form(w,h): h=WRITE.get(h,h);return VAR.get(w,{}).get(h,h)
def merge(w,d):
    o={}
    for h,n in d.items(): h=form(w,h);o[h]=o.get(h,0)+n
    return o
# 演員有這樣講，但要看前後文才對的說法：回傳 True 表示這裡不能用（字典 dict_v7 仍保留）
NEVER={('到','著'),('著','咧'),('差','䆀'),('好像','袂輸'),('香','芳'),('有點','有淡薄仔'),('壞','䆀')}
SURN=set('曾談冷')   # 後面接職稱時是姓，不是「曾經、談話、冷」
def misfit(w,h,prev,nxt):
    if (w,h) in NEVER or (w in SURN and TITLE.match(nxt)): return True
    end=END.match(nxt) or nxt in('的','了')
    if (w,h)==('下','後'): return not re.match('一|次|個|週|禮拜',nxt)
    if (w,h)==('花','開'): return not re.match(r'錢|時間|大錢|[一二三四五六七八九十百千萬兩幾\d]',nxt)
    if (w,h)==('拍','翕'): return bool(re.match('桌|手|胸|肩|背|馬|門|打|掌|賣',nxt))
    if (w,h)==('亂','烏白'): return bool(end or prev in('很','太','好','真','更','會','不','最','這麼','那麼','有點'))
    if (w,h)==('蓋','起'): return bool(end or re.match('被|棉|章|印|子|上|住|好被',nxt))
    if (w,h)==('向','共'): return bool(nxt=='$' or re.match('前|後|左|右|上|下|東|西|南|北|外|內|來|著|陽|光',nxt))
    if (w,h)==('抓','掠'): return bool(re.match('地|癢|藥|傷|住|緊|握|著',nxt))   # 腳底抓地、抓癢
    if (w,h)==('跟','綴'): return not re.match('在|著|上|來|去|過',nxt)
    if (w,h)==('難','歹'): return bool(end)
    return False
HOSPITAL={'可以':'會使','可以的':'會使的','還有':'猶閣有','繳費':'納錢','繳費機':'納錢機','付錢':'納錢','哺乳室':'飼奶室','等候':'聽候','藥':'藥仔','領藥':'領藥仔','帶著':'挈','拿著':'提著','擔心':'煩惱','不見':'拍無見','習慣':'慣勢','不用':'免'}   # 醫院問答用語，照 PM 定版的寫法；只在 domain='hospital' 用
SPLIT=re.compile('^(今天|明天|昨天|後天|當天|吃|不說|要|說(?=慢|快|清|大|小))(.+)$|^(.{2,})(要)$')
def cut(p,domain=None):
    """切詞；表裡沒有的合併詞（今天下午、吃藥、當天要）再拆開。"""
    o=[]
    for w in jieba.cut(p):
        m=SPLIT.match(w)
        if m and w not in NAER and w not in PHRASE and w not in KEEP and not (domain and w in HOSPITAL):
            a=[x for x in m.groups() if x]
            o+= ['不','說'] if a[0]=='不說' else [a[0]]
            o+=a[1:]
        else: o.append(w)
    return o
EXCL=re.compile('營業|本店|本公司|門市|客服|為您|幫您|您')
NEED=re.compile('^(休息|控制|按時|定期|避免|復健|追蹤|怎麼|怎樣|如何|去|到|問|注意|準備|小心|記得|先|看|有|遵守|帶|牽|多|繳|付|花|等|經過|靠)')
def choose(w,prev,nxt,min_share=MIN_SHARE):
    """回傳 (台文, 把握, 依據)；None 表示不換。"""
    if w in PHRASE: return (PHRASE[w],1,'片語')
    if w in BLOCK: return None
    if w=='了' and not END.match(nxt): return None   # 句中的「了」是動作完成，不是「矣」
    if w=='沒用' and not (END.match(nxt) or nxt in('的','了')): return None   # 沒用（過）某物，不是「無效」
    if w=='找' and re.match('^(你|我|錢|零|他|[一二三四五六七八九十百\\d]+|$|\\$)',nxt): return None   # 找錢
    if w in('太','很') and nxt.startswith('不'): return None
    if w=='向來' and prev in('方','方向'): return None
    if w=='地方' and (prev in('從','地方') or nxt in('政府','選舉','文化','特色','自治','法院','稅','新聞','小吃')): return None   # 指地方上，不是「所在」
    if w in('我們','我們的') and (FAMILY.match(nxt) or prev in('給','不准','不讓','帶','教')): return ('阮' if w=='我們' else '阮的',1,'規則')
    t=merge(w,{h:c for h,c in TAI.get(w,{}).items() if not misfit(w,h,prev,nxt)});n=sum(t.values())
    if n>=MIN_TAI:
        sc={}
        for h,c in t.items():
            s=math.log(c)
            for k in('<'+prev,'>'+nxt):
                a=sum(CTX[w].get(g,{}).get(k,0) for g in CTX[w] if form(w,g)==h);b=sum(x.get(k,0) for x in CTX[w].values())
                s+=math.log((a+K*c/n)/(b+K))-math.log(c/n)   # 平滑到沒有前後文時的比例
            sc[h]=s
        # 本來就是常見台語詞（naer 朗讀裡用得跟換法一樣多）就不換，例如 台語、老人
        b=max(t,key=t.get)
        if len(w)>1 and b!=w and CNT.get(w,0)>=5 and CNT.get(w,0)>=.5*CNT.get(b,0): return (w,1,'本來就是台語用詞')
        m=max(sc.values());p={h:math.exp(s-m) for h,s in sc.items()};z=sum(p.values());h=max(p,key=p.get)
        return (h,p[h]/z,'tai8') if p[h]/z>=min_share else None
    if CNT.get(w,0)>=2: return (w,1,'本來就是台語用詞')
    c={h:x for h,x in merge(w,{h:x for h,x in NAER.get(w,{}).items() if not misfit(w,h,prev,nxt)}).items() if x and (len(h)>1 or len(w)==1)}
    if not c: return None
    h=max(c,key=c.get);p=c[h]/sum(c.values())
    return (h,p,'字典') if p>=min_share and len(w)>1 else None
# 正式站 2026-12-29 測過、聽得比較清楚的說法；書面詞照字念三家 TTS 都不清楚
FORCE={'食慾':'胃口','腹瀉':'落屎','肥胖':'大箍','傷口':'空喙','頸椎':'頷頸骨','脊椎':'龍骨','腎臟':'腰子','腎臟病':'腰子病','馬上':'隨','不好':'無好'}
for _a in '血壓 血糖 尿酸 膽固醇 血脂 體溫 眼壓'.split():
    for _x,_y in(('太高','傷懸'),('過高','傷懸'),('太低','傷低'),('過低','傷低')): FORCE[_a+_x]=_a+_y   # 只換整個片語，單換「太高」會弄壞「太高興」
# 正式站 2026-12-30 第十到十八批測過的說法；含否定的詞要連否定詞一起列，不然意思會反
FORCE.update({'疼痛':'疼','會疼痛':'會疼','持續疼痛':'一直疼','哪些':'啥物','偏高':'較懸','偏低':'較低','常見':'定定看著','常見的':'定定看著的','很常見':'真定定看著','最常見':'上定定看著','脊椎外科':'龍骨外科','週日':'禮拜日','星期日':'禮拜日','星期天':'禮拜日','顆':'粒','半顆':'半粒','把手':'共手','門把手':'門手扞仔'})
for _x in ('休診','停診'):
    FORCE.update({_x:'無看診','有'+_x:'無看診','會'+_x:'無看診','不一定'+_x:'凡勢有看診','尚未'+_x:'猶有看診','還沒'+_x:'猶有看診'})
    for _p in '沒有 沒 不 無 不會'.split(): FORCE[_p+_x]='有看診'
    for _p in '並未 並沒有 未 取消 不用 不需要 無需'.split(): FORCE[_p+_x]='照常有看診'
    for _p in '是否 有沒有 會不會 是不是'.split(): FORCE[_p+_x]='是毋是無看診'
    for _p in '有 會'.split(): FORCE[_p+_x+'嗎']='是毋是無看診'
for _q in '一二三四五六七八九十兩幾': FORCE[_q+'週']=_q+'禮拜';FORCE[_q+'顆']=_q+'粒'
# 正式站 2026-12-31 第十九、二十一、二十二批
FORCE.update({'很常見':'定定看著','很常見的':'定定看著的','非常常見':'定定看著','非常常見的':'定定看著的','您':'你','您好':'你好','您們':'恁','您家':'恁兜','外帶':'外帶','鍋子':'鼎','鍋子裡':'鼎內底','鍋子裡面':'鼎內底','放進':'囥入','放進去':'囥入去','掉在':'落佇','掉到':'落到','掉在地上':'落佇塗跤','掉到地上':'落到塗跤','口罩':'口罩','戴口罩':'掛口罩','戴上口罩':'掛口罩','戴著口罩':'掛口罩','擦乾':'拭予焦'})
for _w,_h in (('太太','某'),('先生','翁'),('老婆','某'),('老公','翁'),('爸爸','爸爸'),('媽媽','媽媽'),('父親','老爸'),('母親','老母'),('兒子','後生'),('女兒','查某囝'),('孩子','囡仔'),('小孩','囡仔'),('家人','厝內人'),('家屬','家屬')): FORCE['您'+_w]=FORCE['您的'+_w]='恁'+_h   # 講人家的家人用恁
for _w in '健保卡 證件 身分證 身份證 身分證件 身份證件 證明 雨傘 錢 現金 信用卡 收據 看診收據 藥 藥袋 藥單 處方箋 資料 報告 檢查報告 病歷 手機 文件 印章 存摺 衣服 水 毛巾 隨身物品 個人物品'.split():
    for _p in '帶 帶著 攜帶'.split(): FORCE[_p+_w]='紮'+_w     # 帶東西用紮、帶人用𤆬（戲劇 149、707 次）
FORCE.update({'帶繳費收據':'紮納錢收據','帶著繳費收據':'紮納錢收據','帶著家人的':'紮厝內人的','請帶':'請紮','請帶著':'請紮','請攜帶':'請紮','記得帶':'會記得紮','忘記帶':'袂記得紮','忘了帶':'袂記得紮','沒帶':'無紮','攜帶':'紮','帶走':'紮走'})
for _w,_h in (('你','你'),('您','你'),('我','我'),('他','伊'),('她','伊'),('小孩','囡仔'),('孩子','囡仔'),('小朋友','囡仔'),('家人','厝內人'),('長輩','序大人'),('病人','病人'),('寶寶','嬰仔'),('爸爸','阿爸'),('媽媽','阿母')):
    for _p,_q in (('',''),('請','請'),('要','愛'),('先','先'),('可以','會使')): FORCE[_p+'帶'+_w]=_q+'𤆬'+_h
# 只有名字加稱呼（美嬌小姐、玉蘭醫師）也是人名：兩個字都是常見名字用字、又不是一般詞
GIVEN=set('志明美玲建宏淑芬雅婷怡君家豪俊傑文雄秀英春香光亮國修永傳佩珊德阿滿心大同青冠宇詩涵子軒承恩玉蘭麗金水木火天成順來嬌花月雲鳳珠貞惠慧敏娟芳琴琪瑩雪梅蓮菊桂枝葉旺財福祿壽喜慶發興海山川河清正義仁信忠孝和平安泰龍虎獅馬生長榮華富貴寶銀銘鴻偉強勇剛智仙凱翔翰哲佳欣儀萱妤庭瑜品睿柏廷彥思念開東西南北晴雨晨曦陽星辰曉彤語嫣靜純真愛蜜甜妹弟妙巧良賢達通道理學禮樂書寧康健全新年寬諒諾允誠懇可以高')
NOTNAME=set('明天 今天 天天 晴天 雨天 夏天 冬天 春天 秋天 白天 成天 全家 大家 家家 年年 東西 可以 平年 全年 年月 新年 開年 通年 新月 天亮 天光 生子 葉子 梅子 花子 銀子 家信 來信 書信 開水 香水 良家 通家 東家 新家 弟弟 妹妹 弟妹 新書 書生 花生 來生 長大 高大'.split())
CALL='醫師|醫生|先生|小姐|女士|太太|主任|院長|護理師|藥師|老師|教授|阿姨|伯伯'
LOW='[0-9０-９零一二三四五六七八九十百千兩]'
# 否定＋低於：規定用「至少愛有」，陳述事實用「至少有」；先長後短，不然「沒有低於」會剩下「無無到」
UNDER=(('(?:有沒有|會不會|是不是)','是毋是無到'),('(?:不(?:可以|可|能|得|要|應該|應|宜)|(?:應該|應|必須|須|需要|需|要)不)','至少愛有'),
       ('(?:從來沒有|從來沒|從沒有|從沒|從未)','攏至少有'),('不會','至少會有'),('(?:並沒有|並未|沒有|尚未|未|沒|並不|不)','至少有'))
# 「把手」當名詞（門把、扶手）；「把手伸出來」的把是「共」。後面沒有動詞、前面是量詞或抓握動作，才算名詞
_BA='(?!機|錶|術|續|帕|指|腳|套|邊|臂|掌|肘|部|環|鍊|心|背|上的|伸|抬|舉|放|洗|擦|打|給|交|縮|收|張|握|彎|轉|翻|露|拿|移|鬆開|貼|搭|按|壓|靠|擺|插|泡|弄|包|固定|平|甩|往|向|朝|從|先|都|綁|消毒)'
KNOB=re.compile(rf'(?<!門)(這個|那個|)(?:(?<=[個支隻根的])把手{_BA}|(?<=握)把手{_BA}|(?<=請問)把手{_BA}|(?<=握住|握緊|抓住|抓緊|抓好|抓著|扶好|扶住|扶著|扶穩|拉住|轉動|輪椅|床邊|浴室|廁所|馬桶|抽屜)把手{_BA}|把手(?=$|[，。、！？；：,.!?\s]|壞|斷|鬆了|鬆動|鬆脫|脫落|生鏽|卡住|是|很|太|歪|在哪))')
def shield(z,clear):
    """把人名與「低於＋數字」換成單一佔位字，轉完再放回；回傳 (句子, 佔位表)"""
    box=[]
    def put(x): box.append(x);return chr(0xE100+len(box)-1)
    def name(m):
        w=m[1]
        for n in (3,2):                      # 姓＋雙名，或只有雙名
            g=w[-n:]
            if len(g)<n: continue
            if g[-1]=='和' and len(w)>2 and jieba.FREQ.get(w[-3:-1]): continue   # 物品和醫師：和是連接詞
            if n==3 and not(g[0] in SUR|SURN and all(c in GIVEN for c in g[1:])): continue
            if n==2 and not(all(c in GIVEN for c in g) and g not in NOTNAME): continue
            return w[:-n]+put(g)
        return w[:-1]+put(w[-1]) if w[-1] in SURN else w   # 曾醫師、冷先生、談小姐：單姓
    z=re.sub(rf'([\u4e00-\u9fff]{{1,3}})(?={CALL})',name,z)
    if clear:
        for pat,to in UNDER: z=re.sub(rf'{pat}低於\s*(?={LOW})',lambda m,to=to:put(to),z)
        z=re.sub(rf'(?<![要應需須該])低於\s*(?={LOW})',lambda m:put('無到'),z)   # 「要低於」不能說成愛無到，照舊
        z=re.sub('(?<=[十百千])一起',lambda m:put('一起'),z)   # 十一起車禍：起是量詞，不是「做伙」
        z=KNOB.sub(lambda m:put({'這個':'這个','那個':'彼个'}.get(m[1],'')+'手扞仔'),z)
    return z,box
# 科別、正式名稱、會切錯的詞：整個不動
FIXED='腎臟科 腎臟內科 腎臟外科 腎臟專科 腎臟移植 腎臟醫學會 脊椎科 脊椎中心 頸椎外科 肥胖症 肥胖門診 肥胖醫學 傷口中心 傷口門診 傷口護理師 騎在馬上 馬上風 肩夾擠 光亮 一週年 週年 週歲'.split()
for _w in [*FORCE,*FIXED]: jieba.add_word(_w,freq=20000)
def tidy(h):
    for a,b in ROMAN.items(): h=h.replace(a,b)
    return None if LATIN.search(h) else h
def convert(z,mode='all',domain=None,clear=True):
    """回傳 (台文, [(華語詞, 台文, 把握, 依據)])。clear=True 給合成用，套 FORCE 的固定說法；
    clear=False 給訓練資料用，只照語料的實際講法。有聲音的訓練句不要用本函式標註，要用聽寫判斷。"""
    if any('\ue100'<=c<='\uf8ff' for c in z): box=[]              # 原句就有私用區字元，不佔位
    else: z,box=shield(z,clear)
    out=[];log=[]
    PS=re.split(r'(\s+|[^\w\s]+)',z)
    for q,part in enumerate(PS):
        if not part or not re.search(r'\w',part): out.append(part);continue
        if len(part)==3 and part[0] in SUR and '、' in ''.join(PS[max(0,q-1):q]+PS[q+1:q+2]) and part not in NAER and part not in CNT: out.append(part);continue   # 頓號列舉的三字人名
        T=cut(part,domain);nm=names(T)
        for i,w in enumerate(T):
            r=None
            if i in nm: out.append(w);continue
            if HAN.match(w) and (mode=='all' or len(w)>1):
                p,x=T[i-1] if i else '^',T[i+1] if i+1<len(T) else '$'
                if w in FIXED: log.append((w,None,1,'固定'));out.append(w);continue
                if clear and w in FORCE: log.append((w,FORCE[w],1,'固定說法'));out.append(FORCE[w]);continue
                if domain=='hospital' and w=='領藥' and x.startswith('櫃'): r=None   # 領藥櫃台是名稱
                elif w=='在' and x.startswith('櫃'): r=('佇',1,'規則')
                elif domain=='hospital' and w in HOSPITAL: r=(HOSPITAL[w],1,'醫院')
                elif w=='小時' and p.endswith('個') or w=='個小時': r=None
                elif w=='要' and x.startswith(('是','不')): r=None
                elif w=='要' and NEED.match(x) and not (x.startswith(('去','到')) and re.search('你|您',''.join(T[:i]))) and not re.search('我|他|她|想|誰|就$|快$|正$',''.join(T[:i])): r=('愛',1,'規則')   # 沒有誰想做，多半是「必須」
                elif w=='要': r=choose(w,p,x,.5 if p in('我','我們','你','你們') else .75)
                elif w=='怎麼' and re.match('^(辦|估|走|用|做|說|算|吃|去|知道|操作|辦理)',x) and p!='會': r=('按怎',1,'規則')
                else: r=choose(w,p,x)
                if w in('我們','我們的') and (EXCL.search(part) or (part.startswith('我們') and '您' in z)) and not re.search('一起|一同|吧',part): r=('阮' if w=='我們' else '阮的',1,'規則')   # 店家、醫院對外說的
            if r and r[0]!=w: h=tidy(r[0]);r=(h,*r[1:]) if h else None
            if r: log.append((w,*r));out.append(r[0])
            else:
                if HAN.match(w): log.append((w,None,0,''))
                out.append(w)
    t=''.join(out)
    for i,x in enumerate(box): t=t.replace(chr(0xE100+i),x)
    return t,log
