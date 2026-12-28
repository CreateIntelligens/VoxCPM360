"""華語 → 台文（查表版 v8）。convert(句, mode, domain)：mode='multi' 只換兩字以上的詞，'all' 連單字一起換；
domain='hospital' 改用醫院問答用語。"""
# 查表邏輯沿用語料端交付的 v8，只改資料表的讀取位置；import 時就會載入資料表，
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
    '預約 線上 還是 得 帶 因 是否 對 崩塌 土石流 一線 一道 鍋子 伸港'.split())
END=re.compile('^(\\$|啊|呀|啦|喔|哦|嗎|呢|吧|耶|嘛)$')   # 後面沒有實詞，算句尾
FAMILY=re.compile('^(全家|家|家裡|爸|媽|爸爸|媽媽|爸媽|父母|阿公|阿嬤|爺爺|奶奶|哥哥|姊姊|弟弟|妹妹|老師|學校|公司|店|村|孩子|小孩|小孩子|兄弟|姊妹|夫妻|班|隊)')
PHRASE={'拿著':'提著','謝謝':'多謝','說謝謝':'講多謝','怎麼會':'哪會','不只':'毋但','不只有':'毋但有','吃得下飯':'食會落飯','吃不下飯':'食袂落飯','說不通':'講袂通','行不通':'行袂通','想不通':'想袂通','下輩子':'後世人','上輩子':'頂世人'}   # 整組換，免得切錯
KEEP='六都 下降 六輕'.split()   # 整個詞不拆不換
for w in KEEP: jieba.add_word(w,freq=3000);BLOCK.add(w)
SUR=set('趙錢孫李周吳鄭王馮陳褚衛蔣沈韓楊朱秦許何呂施張孔曹嚴華金魏陶姜謝鄒柏竇章蘇潘葛范彭郎魯韋馬方任袁柳鮑史唐費薛雷賀湯滕羅郝安于傅卞齊康伍余顧孟黃穆蕭尹姚邵汪毛狄宋龐紀舒屈項祝董梁杜阮藍閔麻賈江童顏郭梅盛林刁鍾徐邱駱高夏蔡田胡凌霍虞萬柯管盧莫房裘丁鄧洪包左石崔龔程邢裴陸翁甄封儲段焦侯全班仰仲伊宮甘厲祖武符劉詹葉蒲賴卓池喬翟譚冉莊連巫游簡涂溫尤辜')
FUNC=set('的了是在不和跟與也都就很要有會能說講想來去到給把被讓又再還更最才只沒這那我你他她它嗎呢吧啊')
TITLE=re.compile('^(等|先生|小姐|女士|老師|教授|醫師|醫生|牧師|議員|總統|委員|同學|主任|校長|董事長|導演)')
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
MIN_TAI=3;MIN_SHARE=.5;K=.5
def merge(d):
    o={}
    for h,n in d.items(): h=WRITE.get(h,h);o[h]=o.get(h,0)+n
    return o
HOSPITAL={'可以':'會使','可以的':'會使的','還有':'猶閣有','繳費':'納錢','繳費機':'納錢機','付錢':'納錢','哺乳室':'飼奶室','等候':'聽候','藥':'藥仔','領藥':'領藥仔','帶著':'挈','拿著':'提著','擔心':'煩惱','不見':'拍無見','習慣':'慣勢','不用':'免','要':'愛'}   # 醫院問答用語，照 PM 定版的寫法；只在 domain='hospital' 用
SPLIT=re.compile('^(今天|明天|昨天|後天|當天|吃|不說|要)(.+)$|^(.{2,})(要)$')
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
NEED=re.compile('^(怎麼|怎樣|如何|去|到|問|注意|準備|小心|記得|先|看|有|遵守|帶|牽|多|繳|付|花|等|經過|靠)')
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
    t=merge(TAI.get(w,{}));n=sum(t.values())
    if n>=MIN_TAI:
        sc={}
        for h,c in t.items():
            s=math.log(c)
            for k in('<'+prev,'>'+nxt):
                a=sum(CTX[w].get(g,{}).get(k,0) for g in CTX[w] if WRITE.get(g,g)==h);b=sum(x.get(k,0) for x in CTX[w].values())
                s+=math.log((a+K*c/n)/(b+K))-math.log(c/n)   # 平滑到沒有前後文時的比例
            sc[h]=s
        # 本來就是常見台語詞（naer 朗讀裡用得跟換法一樣多）就不換，例如 台語、老人
        b=max(t,key=t.get)
        if len(w)>1 and b!=w and CNT.get(w,0)>=5 and CNT.get(w,0)>=.5*CNT.get(b,0): return (w,1,'本來就是台語用詞')
        m=max(sc.values());p={h:math.exp(s-m) for h,s in sc.items()};z=sum(p.values());h=max(p,key=p.get)
        return (h,p[h]/z,'tai8') if p[h]/z>=min_share else None
    if CNT.get(w,0)>=2: return (w,1,'本來就是台語用詞')
    c={h:x for h,x in merge(NAER.get(w,{})).items() if x and (len(h)>1 or len(w)==1)}
    if not c: return None
    h=max(c,key=c.get);p=c[h]/sum(c.values())
    return (h,p,'字典') if p>=min_share and len(w)>1 else None
def tidy(h):
    for a,b in ROMAN.items(): h=h.replace(a,b)
    return None if LATIN.search(h) else h
def convert(z,mode='all',domain=None):
    """回傳 (台文, [(華語詞, 台文, 把握, 依據)])"""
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
                if domain=='hospital' and w=='領藥' and x.startswith('櫃'): r=None   # 領藥櫃台是名稱
                elif w=='在' and x.startswith('櫃'): r=('佇',1,'規則')
                elif domain=='hospital' and w in HOSPITAL: r=(HOSPITAL[w],1,'醫院')
                elif w=='要' and x.startswith('是'): r=None
                elif w=='要' and NEED.match(x) and not re.search('我|他|她|想|誰|就$|快$|正$',''.join(T[:i])): r=('愛',1,'規則')   # 沒有誰想做，多半是「必須」
                elif w=='要': r=choose(w,p,x,.5 if p in('我','我們','你','你們') else .75)
                elif w=='怎麼' and re.match('^(辦|估|走|用|做|說|算|吃|去|知道|操作|辦理)',x) and p!='會': r=('按怎',1,'規則')
                else: r=choose(w,p,x)
                if w in('我們','我們的') and EXCL.search(z): r=('阮' if w=='我們' else '阮的',1,'規則')   # 店家、醫院對外說的
            if r and r[0]!=w: h=tidy(r[0]);r=(h,*r[1:]) if h else None
            if r: log.append((w,*r));out.append(r[0])
            else:
                if HAN.match(w): log.append((w,None,0,''))
                out.append(w)
    return ''.join(out),log
