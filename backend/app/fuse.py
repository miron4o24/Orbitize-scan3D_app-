"""Повърхността на предмета от картите на дълбочината на кадрите, слети в обем, вместо реконструкция на Поасон върху
гъстите точки. Картите на OpenMVS са шумни (раирани, няколко десети от процента от разстоянието) и празни по тъмни или
еднообразни части (черната дръжка на дрелка). Гъстите точки наследяват и двете: Поасон върху тях даваше кора от
неравности, а в празнините формата от очертанията (на бучки). AI дълбочината на кадъра (app/depth.py) е гладка и
пълна, но с грешен мащаб и леко огъната. Напасната към собствената карта на кадъра (мащаб и отместване в обратна
дълбочина, после гладко корекционно поле от остатъка), тя запазва измерената форма с чистата повърхност на мрежата и
запълва празнините. След това всеки кадър гласува къде е повърхността, като пресечено разстояние със знак, усреднено в
мрежа от воксели (TSDF), а обвивката от очертанията запълва онова, което никой кадър не е видял (долната страна). При
дрелка: плоски панели, стъпаловидни ръбове и кръгла дръжка вместо бучки. Маската на кадър се брои само където
обвивката е съгласна (консенсусът на маските), така че фон, включен от една маска, остава извън, а всяка измерена
дълбочина извън предмета (маса, стена) все така казва, че пространството пред нея е празно, което изрязва онова, което
очертанията не могат (масата под ръба на предмета, процепа между дръжка и батерия). Работи като собствен процес
(стъпка "fusing depth"): python fuse.py <папка dense> <inputs.npz> <crops.npz> <out.ply>. Папка dense: картите на
дълбочината на OpenMVS (depth*.dmap). crops.npz: изрязванията с дълбочина от app/depth.py. inputs.npz: names (n,)
имена на кадрите (изрязване i е кадър i), to_up (3,3) свят -> координати на мрежата, ground_z (nan: няма маса),
hull_v, hull_f (обвивката от очертанията, неиздълбана, в координати на мрежата). Записва out.ply (координати на
мрежата) и out.json (колко кадъра от колко са използвани)."""

import json
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pymeshlab
import trimesh
from PIL import Image, ImageDraw
from scipy import ndimage, sparse
from scipy.sparse import csgraph
from scipy.sparse import linalg as splinalg
from scipy.spatial import cKDTree
from skimage import measure

if __package__:
    from . import depth as D
    from . import parallel as PAR
    from . import relief as RE
    from . import rims as RI
    from . import settle as SE
else:  # изпълнение като скрипт: импортира пакета по пътя му
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from app import depth as D
    from app import parallel as PAR
    from app import relief as RE
    from app import rims as RI
    from app import settle as SE

# От размера на предмета: клетката на мрежата. 0,25% (400 клетки по него) пази детайла на отпечатък от 10 см до около
# 0,5 мм след размазването по-долу; по-финото само добавяше шум при дрелка.
VOXEL = 0.0025
MAX_VOXELS = 60_000_000  # около 3,5 GB при пика; по-големите мрежи получават по-груби клетки
# От размера на предмета: разстоянието със знак се пресича на това разстояние от повърхността (но поне TRUNC_CELLS
# клетки). Кадрите на истинско видео поставят една и съща стена до 2% по-напред или по-назад; с по-тясна ивица (1,5% до
# 2026-12-28) двете групи не се срещаха и ставаха две повърхности: люспа върху стъклото на трактор, ями по двигателя му.
# Срещу точни форми (Google NAVI, само видимото, 1,5% -> 3%): трактор 0,369% -> 0,326%, автобус 0,189% -> 0,163%.
TRUNC = 0.03
TRUNC_CELLS = 6
# Толкова клетки зад повърхността си кадърът гласува винаги. По-навътре - само ако клетката не е празна за
# кадри от другата страна: иначе широката ивица минава през тънките части и ги надебелява или изяжда (меч и козирка на
# фигурка: 12% от тънкото изчезваше, сега 3%). От неговата страна: посоката му и средната посока към кадрите, за които
# клетката е празна, са на косинус поне SAME_SIDE. С BEHIND 2 тънкото е по-точно (плочка от 4 клетки не надебелява), но
# животните излизат по-зле (носорог 0,263% вместо 0,236%, лъв 0,189% вместо 0,179%). SIDE_CELLS: клетките на мрежата
# за тези посоки, в клетки на обема.
BEHIND = 6
SAME_SIDE = 0.5
SIDE_CELLS = 3
MIN_CONF = 0.5  # увереността на OpenMVS, под която измерена дълбочина не се брои (медианата при дрелка: 0,8)
FIELD = 0.01  # от дългата страна на изрязването: колко гладка е корекцията на AI дълбочината (при дрелка: 10 пиксела)
# Корекцията далеч от измерени пиксели (гладка кожа на фигурка: измерени са само ръбовете на очите, веждите и върхът
# на носа) идва от все по-широко осредняване (вижте spread), вместо да пада до нула: с нула лицето беше на две нива,
# с кратер около всяко око и носа. FIELD_KNOWN: дял на измерените пиксели в осредняването, под който се гледа по-широко.
FIELD_KNOWN = 0.1
# AI дълбочината греши различно за различните бои и материали: при фигурка тя слага гладката кожа на лицето с 1-2 мм
# по-навътре спрямо косата, а черните очи вдлъбва. Измерени по лицето са само ръбовете на очите, веждите, носът и
# брадичката; с една обща корекция кожата до тях се вдигаше, а по-далеч оставаше при тази на косата: лице на бучки, с
# кратер около всяко око. Затова корекцията се смята поотделно за всеки тон на кадъра (FIELD_TONES нива на сивото, в
# клетки от FIELD_CELL пиксела): пиксел я взема от измерените пиксели със своя тон до FIELD_REACH удвоявания на
# осредняването далеч (поне FIELD_SAME от ядрото), и чак тогава от общата.
FIELD_TONES = 8
FIELD_CELL = 4
FIELD_SAME = 0.02
FIELD_REACH = 4
# Неизмерен остров, ограден от измерени пиксели (черно гланцово око: измерен е само ръбът му): формата на AI в него
# не е потвърдена от нищо, а AI вдлъбва тъмната боя. Плитък релеф там (до FIELD_SHALLOW от ширината на острова) не е
# за вярване: островът става гладка повърхност, опъната между измерения си ръб (вижте membrane). По-дълбокото остава
# (истинска дупка). Само острови до FIELD_ISLAND от дългата страна на изрязването навътре от ръба си и оградени
# поне на FIELD_FENCED. FIELD_SHALLOW 0: изключено.
FIELD_SHALLOW = 0.15
FIELD_ISLAND = 0.04
FIELD_FENCED = 0.8
# Измерената дълбочина гласува сама (а не чрез AI дълбочината, напасната към нея) на две места. Първо: където е на над
# RAW_OFF (от разстоянието на пресичане) от напаснатата - там AI е размазала ръб или е сляла тънка част с това зад нея
# (меч на фигурка до крака: през процепа се вижда основата, а AI го затваряше с ципа). Второ: в ивицата покрай
# очертанието, която маските пазят извън "вътрешността" (2% от предмета; AI там се размазва към фона) - иначе
# всичко по-тънко от двойно това (меч, ръка, уши, връх на лист) идваше само от обвивката. И на двете места само ако
# съседните кадри виждат повърхността на същото място (вижте agreeing): по гланц (златна основа) суровите карти
# грешат различно във всеки кадър и оставяха пъпки. RAW_WEIGHT: гласът ѝ там. RAW_OFF 0: изключено.
# От 0,5 и 0,5 станаха почти 0 и 1 (2026-12-24): измереното води навсякъде, където съседите го потвърждават, а AI
# запълва останалото. Срещу точната форма (scripts/video_lab.py): лъв 0,139% -> 0,110% от размера, фигура 0,210% ->
# 0,197%; гривата, стопена от AI дълбочината, се връща.
RAW_OFF = 0.001
RAW_WEIGHT = 1.0
# Точка от повърхността на кадър, през която поне THROUGH_VIEWS от съседните кадри виждат нещо по-далечно (всичко
# измерено от тях в прозорец от THROUGH_PX пиксела около нея е с над THROUGH от пресичането зад нея), а под AGREE_VIEWS
# я потвърждават, не е повърхност: AI дълбочината затваря процепите между тънки части с ципа (между краката на
# фигурка, между меча и крака), която никой друг кадър не вижда. Такава точка не гласува. Измерена дълбочина, която
# се разминава с AI (RAW_OFF), без съседите да потвърдят нито едната, гласува с UNSURE. THROUGH_VIEWS 0: изключено.
THROUGH_VIEWS = 2
THROUGH = 0.5
THROUGH_PX = 5
# Измерена дълбочина на предмета се брои само ако картите на поне CHECK_VIEWS от CHECK_ASK съседни кадъра са измерили
# повърхност на същото място (до CHECK_NEAR от пресичането). По гладка едноцветна част (шапката на фигурка) OpenMVS
# съвпада погрешно: до 5% от размера по-дълбоко, с увереност 0,6, а AI дълбочината, напасната към тези пиксели, тръгваше
# след тях - кратери. CHECK_LEAST: дял потвърдени, под който кадърът се напасва по всичко измерено, както преди.
# CHECK_VIEWS 0: изключено. Срещу точната форма: фигура 0,193% -> 0,185% от размера, лъв 0,101% -> 0,095%; кратерите
# по шапката намаляват, но остават.
CHECK_VIEWS = 2
CHECK_ASK = 6
CHECK_NEAR = 0.25
CHECK_LEAST = 0.1
# Втората проверка е от независим източник, само с дълбочината от всички кадри заедно (app/multiview.py; с тази от
# един кадър лъвът стана 0,095% -> 0,183%): измерен пиксел, който се разминава с AI дълбочината на кадъра (напасната
# само с мащаб и отместване) с над PRIOR_NEAR от размера, нито гласува, нито коригира AI, а на негово място AI гласува
# с PRIOR_WEIGHT от обичайното. Двете грешат по различни причини и рядко на едно място; точка се вижда от около 14
# кадъра, така че пропуснатите не липсват. 0: изключено. Потвърденото от поне PRIOR_SURE от CHECK_ASK съседи (всички) остава,
# каквото и да казва AI: по добра повърхност се потвърждават взаимно 70-90% от кадрите, в кратерите - 35%.
# Срещу точната форма (scripts/video_lab.py), шапката на фигурката: най-лошият 1% от 2,1% на 0,7% от размера, посоката на
# 90% от повърхността от 33 на 14 градуса; цялата фигура 0,185% -> 0,194%. С 4 или 5 съседа остава дупка.
PRIOR_NEAR = 0.015
PRIOR_SURE = 6
PRIOR_WEIGHT = 0.2
AI_WEIGHT = 0.5  # глас, където само AI е видял повърхността (измерени пиксели: 1)
FREE_WEIGHT = 0.3  # глас за празно пространство пред повърхността: издълбава, но един грешен кадър не може да пробие дупка
AI_FREE = 0.3  # и от него, където само AI е видял повърхността (без това дръжката на дрелка се разкъсваше)
HULL_WEIGHT = 0.3  # думата на обвивката от очертанията, част от тази на един кадър
# Където очертанието на кадър минава по обвивката, а погледът е по повърхността ѝ (вижте rim_support), предметът
# наистина я докосва: там думата ѝ е толкова кадъра (при RIM_FULL такива кадъра). AI дълбочината прави печат и
# боядисани петна релефни (лого по метална колонка, очите на фигурка - вдлъбнатини), а лъскав метал дава шумни карти
# на OpenMVS; обвивката там е вярна (колонка: страната е докосната от очертанията на 24 кадъра наоколо).
HULL_RIM = 30.0
# Дълбочината на кадър се брои изцяло само където поне AGREE_VIEWS от съседните кадри виждат повърхността на същото
# място (до AGREE_NEAR от пресичането; вижте agreeing); другаде гласът ѝ е UNSURE от обичайния. Лъскав метал и
# гланцова боя дават различна дълбочина от всеки кадър (отраженията се местят): там решава обвивката (HULL_RIM), а
# където кадрите са съгласни (коса, гънки, ръце) - дълбочината, и детайлът остава.
AGREE_VIEWS = 3
AGREE_NEAR = 0.5
AGREE_ASK = 6  # съседни кадри, които се питат (най-близките по посока, поне AGREE_APART градуса встрани)
AGREE_APART = 4.0
UNSURE = 0.15
# Всичко това е само за предмет, на чиято дълбочина като цяло не може да се вярва: кадрите са съгласни за под
# AGREE_SHINY от повърхността му (изцяло при AGREE_RAMP по-малко). Метална колонка: 14-18%; фигурка от матова
# пластмаса: 67%; плетена тиква: 91%. При фигурката съгласието пада и там, където малко кадри виждат (между краката,
# под брадичката), а там обвивката не е предметът: наложена, тя сливаше краката и заобляше тялото.
AGREE_SHINY = 0.5
AGREE_RAMP = 0.2
RIM_FULL = 3
RIM_ACROSS = 0.2  # синус на ъгъла между погледа и повърхността на обвивката, под който кадърът минава по нея
RIM_PX = 2.0  # пиксели от очертанието на обвивката в кадъра
# От размера: колко дълбоко по лъча на погледа може да е ивицата на обвивката при един пиксел от очертанието. Заоблена
# страна се докосва в точка (ивица до 0,2 от размера при RIM_ACROSS); плосък капак, гледан по ръба, или "шатрата" над
# него (обвивката над плосък връх, гледан само отниско) лежат по целия лъч - очертанието не казва къде е предметът.
RIM_DEEP = 0.35
RIM_NEAR = 200  # върхове наоколо, чиято опора се осреднява (малките петна без опора между фасетите на обвивката)
RIM_ENOUGH = 0.05  # осреднена опора, при която обвивката получава цялото HULL_RIM
# Дял на кадрите, видели едно място, чиято дълбочина там е за вярване: над него обвивката не се налага, под
# половината му - изцяло. Броят не стига: по лъскав метал 30% от пикселите са "съгласни" случайно (колонка), и няколко
# такива кадъра изключваха обвивката по почти цялата страна; по коса и дрехи на фигурка съгласни са 78%.
RIM_SHARE = 0.6
OUTSIDE = 0.02  # от размера: отвъд това извън обвивката нищо не се слива (масата и стаята)
FLOOR_BAND = 0.06  # от размера: колко високо над масата може да стигне лист от нея (меката възглавница се издува)
FLAP = 0.0125  # от размера: по-тънките от двойно това листове там са маса, а не предмет (вижте floor_sheet)
HULL_POINTS = 1_000_000  # точки вътре в обвивката, нарисувани във всеки кадър за проверка на маската му (вижте hull_view)
BLUR = 1.5  # клетки: осредненият обем се заглажда преди извличане на повърхността (без това: трохи и ръбове)
FACES = 200_000
CRACK_NARROW = 2.0  # клетки: пукнатина е до два пъти толкова широка (1% от размера) ...
CRACK_DEEP = 2.5  # ... и поне толкова дълбока под повърхността наоколо; 0: не се търсят (вижте fill_cracks)
# Заглаждане, което пази ръбовете (вижте smooth_keeping_edges): стена се усреднява със съседите си само доколкото
# нормалите им са близки (SMOOTH_TURN, разлика на единичните нормали: 0,35 е около 20 градуса), така че ситните
# вълни по гладка повърхност изчезват, а ръб или стъпало остават остри. 0 прохода: изключено.
SMOOTH_PASSES = 5
SMOOTH_TURN = 0.35
SMOOTH_MOVES = 30  # проходи, които местят върховете към новите нормали
# Спокойна повърхност (гладка кожа на лице, стена на кутия) получава много по-силно заглаждане (CALM_PASSES прохода с
# тесен допуск CALM_TURN): слетите кадри оставят по нея плитки вълни (0,2-0,3 мм на 5 мм при фигурка: "възглавнички"
# около очите и между тях), които се виждат само защото всичко наоколо е гладко. Спокойна = силното заглаждане върти
# нормалите ѝ средно с под CALM_LOW градуса (нищо над CALM_HIGH; осреднено през CALM_AROUND съседства): коса, гънки и
# плетка се въртят с повече и остават както са. CALM_PASSES 0: изключено.
# 25 топяха и гривата на лъв; 8 пазят почти целия детайл (срещу точната форма 0,101% вместо 0,110%, без заглаждане
# 0,096%), а шумът на истинско видео по гладките места пак се маха.
CALM_PASSES = 8
CALM_TURN = 0.18
CALM_MOVES = 40
CALM_LOW = 5.0
CALM_HIGH = 9.0
CALM_AROUND = 6
# Вдлъбнатини по гладък предмет (боядисана ламарина, пластмаса; вижте calm_dents): по еднаква боя няма какво да се
# съпостави между кадрите, дълбочината там е само предположение и оставя вълни, широки 2-8% от размера и дълбоки 0,1-0,2%:
# под един пиксел, но на светлината личат като удари. Изглаждат се вълните, по-къси от DENT_WAVE (от размера), където
# повърхността, осреднена през DENT_OVER от размера, се върти с под DENT_BEND градуса; по ръбовете - само най-ситните
# (DENT_EDGE), за да не остават на зъбци. Никой връх не се мести с повече от DENT_MOST от размера.
# Животно, цвете или плетка имат истински вълни със същата ширина и не се пипат: решава каква част от повърхността е
# гладка и през 2 * DENT_OVER (автобус 55%, къщичка 42%, трактор 41%; цветя 16%, носорог 9%, лъв 4%, динозавър 2%).
# Посоката на равните места срещу точната форма: автобус 6,8 -> 6,1 градуса, трактор 8,1 -> 7,4, къщичка 6,3 -> 5,9.
DENT_WAVE = 0.12
DENT_OVER = 0.01
DENT_BEND = 10.0
DENT_EDGE = 0.1
DENT_MOST = 0.005
DENT_SMOOTH = (0.2, 0.35)  # под първото нищо не се пипа, над второто - напълно
# Тяло на въртене около отвесна ос, стъпило на масата (кръгла основа на фигурка, чаша, ваза; вижте turned_shape):
# страничната стена на пояси, високи TURN_BAND от размера, всеки на TURN_SECTORS сектора. Пояс е кръгъл, ако
# най-външната стена на поне TURN_SHARE от секторите му е до SNAP_TOL от една окръжност; поне TURN_TALL от размера
# такива пояси един над друг с обща ос са тяло на въртене и стената им отива точно върху профила му (до SNAP_WIDE).
# Гланцова основа излизаше на бучки, а където маските я бяха отрязали (сянката под ръба ѝ) - нагризана: оградена
# от профила вдлъбнатина до TURN_DENT от размера се запълва до него. TURN_TALL 0: изключено.
TURN_BAND = 0.01
TURN_SECTORS = 36
TURN_SHARE = 0.6
TURN_TALL = 0.06
# Поредицата започва най-много толкова пояса над масата: това е стойка, а не кръгла шапка на фигура (на Марио шапката
# ставаше на ламаринен капак; срещу точната форма грешката падна от 0,220% на 0,210%, на лъв от 0,147% на 0,139%).
TURN_FOOT = 5
TURN_DENT = 0.05
# Равнини и цилиндри (вижте snap_shapes) там, където държи обвивката (дълбочината не е за вярване: лъскав метал):
# обвивката от очертанията е на фасети и леко крива, а предметът е точна форма. SNAP_TOL: от размера, колко далеч от
# формата са върховете, по които тя се намира (с нормала до SNAP_TURN от нейната); намерена, тя прибира и върховете
# до SNAP_WIDE от нея (неравностите вътре в нея и заобления ръб). Форма се приема само ако покрива толкова от цялата
# повърхност: равнина SNAP_FLAT, цилиндър SNAP_ROUND (тиква: два "цилиндъра" по 10-13% - не се приемат).
SNAP_TOL = 0.012
SNAP_WIDE = 0.03
SNAP_TURN = 25.0
SNAP_FLAT = 0.08
SNAP_ROUND = 0.2
SNAP_TRIES = 400
SNAP_HELD = 0.5  # връх е "където държи обвивката" при поне толкова от HULL_RIM там
SNAP_SPREAD = 40
SNAP_LEAN = 0.3  # наклон на нормалите по оста (по радиуса на единица път), над който не е цилиндър
SNAP_SQUARE = 8.0  # градуса между равнина и напречната на ос на цилиндър, под които става точно напречна
SNAP_FENCED = 0.8
SNAP_PATCH = 0.15
SNAP_FILL = 0.1
# Думата на кадър за повърхност намалява с това колко косо я вижда (косинусът между лъча му и нормалата на
# повърхността, никога под FACING_MIN): при плъзгащ ъгъл пиксел покрива дълга ивица повърхност и грешката на
# дълбочината му лежи по повърхността. 0: изключено.
FACING_MIN = 0.15
# Втори проход пропуска гласове за повърхност на кадър, които се разминават със средното от първия с повече от това
# (от разстоянието на пресичане): иначе един кадър с грешно напасната AI дълбочина (тъмна пластмаса, малко измерени
# пиксели) оставя ивица или бучка. 0: един проход. При дрелка (80 кадъра) с FACING_MIN: 19% от гласовете отпадат,
# ивиците по черната дръжка почти изчезват, средното огъване между съседни стени 3,4° -> 3,1°, а гъстите точки остават
# толкова близо до повърхността (медиана 0,23% от размера). По-голямото заглаждане на корекцията (FIELD 0,03-0,05)
# също успокояваше дръжката, но изкривяваше тялото (точките на 0,36-0,47%): не е направено.
OUTLIER = 0.3
SETTLE = True  # дълбочините първо се наместват една спрямо друга (app/settle.py); без това кадрите на трактор се съгласяват
# само за 41% от повърхността му (с него: 60%) и покривът му ставаше пирамида от обвивката
RELIEF = True  # плиткият релеф на гладък предмет се връща от посоките в кадрите (app/relief.py)
PASSES = 2  # проходи за гласуване, всеки пропуска несъгласуваното с предишния (1: нищо не се пропуска)
BLOCK = 500_000  # клетки, върху които една нишка работи наведнъж (вижте vote_block)


def note(text: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


@dataclass
class DepthMap:
    image: str  # името на файла на кадъра
    image_size: tuple[int, int]  # (w, h)
    K: np.ndarray  # за разделителната способност на картата на дълбочината
    R: np.ndarray  # свят -> камера
    C: np.ndarray  # център на камерата
    depth: np.ndarray  # (h, w), 0 = няма
    conf: np.ndarray | None


HEADER = "<HBBIIIIff"  # име 'DR', флагове, допълване, изображение w, h, дълбочина w, h, диапазон на дълбочината
HAS_NORMAL, HAS_CONF, HAS_VIEWS = 2, 4, 8


def read_dmap(path: Path) -> DepthMap:
    """Суровата карта на дълбочината на OpenMVS (DepthMap.cpp, ExportDepthDataRaw). Чете се само нужното от файла
    (около 50 MB на кадър), и то като отделни масиви: част от общ буфер би държала целия файл в паметта."""
    with open(path, "rb") as f:
        magic, flags, _, iw, ih, dw, dh, _, _ = struct.unpack(HEADER, f.read(struct.calcsize(HEADER)))
        if magic != struct.unpack("<H", b"DR")[0]:
            raise ValueError(f"{path.name}: not a depth map")
        (n,) = struct.unpack("<H", f.read(2))
        image = Path(f.read(n).decode("utf-8", "replace")).name
        (nids,) = struct.unpack("<I", f.read(4))
        f.seek(4 * nids, 1)
        K, R, C = np.fromfile(f, np.float64, 9), np.fromfile(f, np.float64, 9), np.fromfile(f, np.float64, 3)
        area = dw * dh
        size = f.tell() + 4 * area * (1 + 3 * bool(flags & HAS_NORMAL) + bool(flags & HAS_CONF) + bool(flags & HAS_VIEWS))
        if size != path.stat().st_size:
            raise ValueError(f"{path.name}: unexpected layout")
        depth = np.fromfile(f, np.float32, area).reshape(dh, dw)
        conf = None
        if flags & HAS_CONF:
            f.seek(12 * area if flags & HAS_NORMAL else 0, 1)
            conf = np.fromfile(f, np.float32, area).reshape(dh, dw)
    return DepthMap(image, (iw, ih), K.reshape(3, 3), R.reshape(3, 3), C, depth, conf)


def at_image_size(dm: DepthMap) -> DepthMap:
    """Картата на дълбочината при разделителната способност на кадъра (пикселите на изрязванията), ако OpenMVS е
    работил при по-малка."""
    h, w = dm.depth.shape
    iw, ih = dm.image_size
    if (w, h) == (iw, ih):
        return dm
    rows = np.minimum((np.arange(ih) * h / ih).astype(int), h - 1)
    cols = np.minimum((np.arange(iw) * w / iw).astype(int), w - 1)
    K = dm.K.copy()
    K[0] *= iw / w
    K[1] *= ih / h
    conf = dm.conf[np.ix_(rows, cols)] if dm.conf is not None else None
    return DepthMap(dm.image, dm.image_size, K, dm.R, dm.C, dm.depth[np.ix_(rows, cols)], conf)


def spread(values: np.ndarray, known: np.ndarray, sigma: float, reach: int = 99,
           beyond: np.ndarray | None = None, enough: float = FIELD_KNOWN) -> np.ndarray:  # fmt: skip
    """Стойностите на известните пиксели (`known`: тегло 0..1), осреднени с Гаусово ядро и продължени гладко върху
    останалите: където известните са под `enough` от ядрото, стойността идва от същото осредняване върху двойно
    по-едра мрежа (и така нататък, най-много `reach` пъти), така че далеч от известните остава най-близкото им
    средно, а не нула. Отвъд `reach`: стойностите `beyond` (ако са дадени)."""
    values, known = values.astype(np.float32), known.astype(np.float32)
    num = ndimage.gaussian_filter(values * known, sigma)
    den = ndimage.gaussian_filter(known, sigma)
    near = num / np.maximum(den, 1e-6)
    h, w = values.shape
    if den.min() >= enough:
        return near
    t = np.clip(den / enough, 0, 1)
    if reach <= 0 or min(h, w) < 4 or not known.any():
        return t * near + (1 - t) * beyond if beyond is not None else near
    v2, k2 = in_cells(values * known, 2), in_cells(known, 2)
    far = spread(v2 / np.maximum(k2, 1e-6), k2, sigma, reach - 1, None if beyond is None else in_cells(beyond, 2),
                 enough)  # fmt: skip
    return t * near + (1 - t) * from_cells(far, 2, (h, w))


def in_cells(a: np.ndarray, c: int) -> np.ndarray:
    """Средното на всяка клетка от c x c пиксела (непълните в края се допълват с крайните стойности)."""
    h, w = a.shape
    full = np.pad(a.astype(np.float32, copy=False), ((0, -h % c), (0, -w % c)), mode="edge")
    return full.reshape(full.shape[0] // c, c, full.shape[1] // c, c).mean((1, 3))


def from_cells(a: np.ndarray, c: int, shape) -> np.ndarray:
    return ndimage.zoom(a, c, order=1, mode="nearest", grid_mode=True)[: shape[0], : shape[1]]


def membrane(values: np.ndarray, free: np.ndarray) -> np.ndarray:
    """Стойностите върху клетките `free`, заменени с гладка повърхност, опъната между останалите като сапунен филм
    (уравнението на Лаплас): равнина остава равнина, така че остров в наклонена стена се запълва по наклона ѝ."""
    out = values.astype(np.float64)
    if not free.any():
        return out
    h, w = values.shape
    number = np.full((h, w), -1, np.int64)
    number[free] = np.arange(free.sum())
    n = int(free.sum())
    rows, cols, degree, rhs = [], [], np.zeros(n), np.zeros(n)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        here = number[max(0, -dy) : h - max(0, dy), max(0, -dx) : w - max(0, dx)]
        there = number[max(0, dy) : h - max(0, -dy), max(0, dx) : w - max(0, -dx)]
        value = out[max(0, dy) : h - max(0, -dy), max(0, dx) : w - max(0, -dx)]
        on = here >= 0
        np.add.at(degree, here[on], 1)
        both = on & (there >= 0)
        rows.append(here[both])
        cols.append(there[both])
        np.add.at(rhs, here[on & (there < 0)], value[on & (there < 0)])
    rows, cols = np.concatenate(rows + [np.arange(n)]), np.concatenate(cols + [np.arange(n)])
    vals = np.concatenate([np.full(len(rows) - n, -1.0), degree])
    out[free] = splinalg.spsolve(sparse.csc_matrix((vals, (rows, cols)), shape=(n, n)), rhs)
    return out


def toned_field(r: np.ndarray, good: np.ndarray, tone: np.ndarray, sigma: float) -> np.ndarray:
    """Корекцията на AI дълбочината (вижте FIELD_TONES): остатъкът r на измерените пиксели `good`, осреднен и
    продължен върху останалите поотделно за всеки тон (tone: сивото на кадъра, 0..1)."""
    c = FIELD_CELL
    s = sigma / c
    k = in_cells(good, c)
    blind = spread(in_cells(r * good, c) / np.maximum(k, 1e-6), k, s)
    at = tone * (FIELD_TONES - 1)
    out = np.zeros(r.shape, np.float32)
    for b in range(FIELD_TONES):
        share = np.clip(1 - np.abs(at - b), 0, 1).astype(np.float32)
        if not share.any():
            continue
        kb = in_cells(good * share, c)
        own = blind
        if kb.any():
            own = spread(in_cells(r * good * share, c) / np.maximum(kb, 1e-6), kb, s, FIELD_REACH, blind, FIELD_SAME)
        out += share * from_cells(own, c, r.shape)
    return out


def islands(full: np.ndarray, inv: np.ndarray, good: np.ndarray, inner: np.ndarray, focal: float) -> np.ndarray:
    """Обратната дълбочина `full` с плиткия релеф на AI в неизмерените острови (вижте FIELD_SHALLOW), заменен с
    гладка повърхност през измерения им ръб. inv: измерената обратна дълбочина върху пикселите `good`."""
    c = FIELD_CELL
    k = in_cells(good, c)
    known = k >= 0.5
    lab, n = ndimage.label(in_cells(inner, c) > 0.5)
    if n == 0 or not known.any():
        return full
    body = lab == 1 + int(np.argmax(ndimage.sum(np.ones(lab.shape), lab, range(1, n + 1))))
    lab, n = ndimage.label(body & ~known)
    if n == 0:
        return full
    deep = ndimage.distance_transform_edt(lab > 0)
    limit = FIELD_ISLAND * max(full.shape) / c
    outside = ~ndimage.binary_erosion(body, iterations=2)
    found = []
    for j, where in enumerate(ndimage.find_objects(lab), 1):
        where = tuple(slice(max(0, a.start - 2), a.stop + 2) for a in where)
        island = lab[where] == j
        if island.sum() < 4 or deep[where][island].max() > limit or (island & outside[where]).any():
            continue
        rim = ndimage.binary_dilation(island) & ~island
        if (rim & known[where]).sum() >= FIELD_FENCED * rim.sum():
            found.append((where, island))
    if not found:
        return full
    free = np.zeros(lab.shape, bool)
    for where, island in found:
        free[where] |= island
    # Ръбът: измерената дълбочина, леко осреднена (а където не е измерен - каквото е сега).
    cur = in_cells(full, c)
    edge = ndimage.gaussian_filter(in_cells(inv * good, c), 1.0) / np.maximum(ndimage.gaussian_filter(k, 1.0), 1e-6)
    flat = membrane(np.where(known, edge, cur), free)
    change = np.zeros(lab.shape, np.float32)
    for where, island in found:
        # релефът на AI спрямо гладката повърхност, като дял от ширината на острова
        width = 2 * deep[where][island].max() * c / focal / np.median(cur[where][island])
        relief = np.percentile(np.abs(1 / cur[where][island] - 1 / flat[where][island]), 90)
        if relief <= FIELD_SHALLOW * width:
            change[where][island] = (flat - cur)[where][island]
    if not change.any():
        return full
    return full + from_cells(change, c, full.shape)


def completed(dm: DepthMap, disp: np.ndarray, box, inner: np.ndarray, allowed: np.ndarray, core: np.ndarray,
              tone: np.ndarray | None = None, tight: np.ndarray | None = None, off: float = 0.0,
              sure: np.ndarray | None = None, prior: float = 0.0):  # fmt: skip
    """Дълбочината на кадъра върху изрязването му: AI дълбочината, напасната към измерената, върху пикселите на
    предмета: вътрешността на маската и на обвивката (`core`: където маската е пропуснала тъмна част, черен спусък
    на дрелка), но само където обвивката се вижда (`allowed`). Връща (depth, weight, free, own, near), 0 където няма
    нищо, или None, ако двете не пасват. tone: сивото на изрязването (0-255), ако е запазено (вижте FIELD_TONES).
    tight, off:
    очертанието на обвивката в кадъра и разстоянието (световни единици), над което измерената дълбочина гласува сама
    (вижте RAW_OFF). free: измерената дълбочина на другите пиксели, която показва само празно пространство (пред
    пропуснат пиксел от предмета пак е празно). own: измерената дълбочина там, където би гласувала сама (или None).
    near: най-близкото измерено в прозорец от THROUGH_PX пиксела около всеки пиксел (или None; вижте THROUGH_VIEWS).
    sure: колко съседни кадъра потвърждават всеки измерен пиксел (вижте CHECK_VIEWS). prior: световни единици, над които
    измереното и AI се разминават (вижте PRIOR_NEAR)."""
    x0, y0, x1, y1 = box
    dep = dm.depth[y0:y1, x0:x1]
    if dep.shape != disp.shape:
        return None
    conf = dm.conf[y0:y1, x0:x1] if dm.conf is not None else np.ones_like(dep)
    measured = (dep > 0) & (conf >= MIN_CONF)
    inner = (inner | core) & allowed
    on = inner & measured
    if sure is not None and (on & (sure >= CHECK_VIEWS)).sum() >= max(500, CHECK_LEAST * on.sum()):
        measured &= (sure >= CHECK_VIEWS) | ~allowed  # около предмета (маса, стена) всичко измерено още показва празно пространство
        on = inner & measured
    if on.sum() < 500:
        return None
    inv = np.where(dep > 0, 1 / np.maximum(dep, 1e-12), 0)
    (a, b), err = D.fit_scale(disp[on], inv[on], np.ones(int(on.sum())))
    if a <= 0 or err > D.MAX_ERROR:
        return None
    base = a * disp + b
    apart = np.zeros(on.shape, bool)
    if prior > 0:
        apart = on & (np.abs(dep - 1 / np.maximum(base, 1e-12)) > prior)
        if sure is not None:
            apart &= sure < PRIOR_SURE
        if (on & ~apart).sum() >= max(500, CHECK_LEAST * on.sum()):
            measured, on = measured & ~apart, on & ~apart
        else:
            apart[:] = False
    # Каквото оставят мащабът и отместването, заглаждано в поле (мрежата леко огъва повърхностите); силно отклонените
    # отпадат.
    r = np.where(on, inv - base, 0)
    med = np.median(r[on])
    mad = 1.4826 * np.median(np.abs(r[on] - med))
    good = on & (np.abs(r - med) <= 4 * mad) if mad > 0 else on
    sigma = max(3.0, FIELD * max(disp.shape))
    if tone is None:
        full = base + spread(r, good, sigma)
    else:
        full = base + toned_field(r, good, tone.astype(np.float32) / 255, sigma)
        if FIELD_SHALLOW > 0:
            full = islands(full, inv, good, inner, float(dm.K[0, 0]))
    ok = inner & (full > 0)
    depth = np.where(ok, 1 / np.maximum(full, 1e-12), 0).astype(np.float32)
    weight = np.where(on, 1.0, np.where(apart, AI_WEIGHT * PRIOR_WEIGHT, AI_WEIGHT)).astype(np.float32) * ok
    own = near = None
    if off > 0 and tight is not None:
        own = np.where(measured & np.where(ok, np.abs(dep - depth) > off, tight), dep, 0).astype(np.float32)
        if THROUGH_VIEWS > 0:
            near = ndimage.minimum_filter(np.where(measured, dep, np.inf).astype(np.float32), size=THROUGH_PX)
            near[~np.isfinite(near)] = 0
    if FACING_MIN > 0:
        weight *= np.clip(facing(depth, dm.K, box), FACING_MIN, 1.0)
    free = np.where(measured & ~ok, dep, 0).astype(np.float32)
    return depth, weight, free, own, near


def facing(depth: np.ndarray, K: np.ndarray, box) -> np.ndarray:
    """За всеки пиксел от дълбочината на изрязване: косинусът между лъча на камерата и нормалата на повърхността (1:
    право). Пиксели без дълбочина или до такъв получават 1 (така или иначе не гласуват за повърхност)."""
    x0, y0, x1, y1 = box
    z = depth.astype(np.float32)
    u = (np.arange(x0, x1, dtype=np.float32) - np.float32(K[0, 2])) / np.float32(K[0, 0])
    v = (np.arange(y0, y1, dtype=np.float32) - np.float32(K[1, 2])) / np.float32(K[1, 1])
    P = np.stack([u[None, :] * z, v[:, None] * z, z], -1)
    n = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
    ray = np.stack([np.broadcast_to(u[None, :], z.shape), np.broadcast_to(v[:, None], z.shape), np.ones_like(z)], -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        cos = np.abs((n * ray).sum(-1)) / (np.linalg.norm(n, axis=-1) * np.linalg.norm(ray, axis=-1))
    holes = ndimage.minimum_filter(z, size=3) <= 0
    return np.where(holes | ~np.isfinite(cos), 1.0, cos).astype(np.float32)


def hull_view(points: np.ndarray, spacing: float, dm: DepthMap, box) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Къде се вижда обвивката в изрязването (точките от вътрешността ѝ, световни, всяка нарисувана широка колкото
    разстоянието между тях), ядрото ѝ далеч от очертанието (толкова навътре, колкото app/depth.py пази вътрешността
    на маските: дълбочината се размазва при очертанието) и самото ѝ очертание (без това разширяване). Обвивката е
    това, за което маските на повечето кадри са съгласни, така че парче фон, включено от маската на един кадър (стол
    зад дръжката на дрелка, ивица маса, плакат), е извън нея, а част, пропусната от една маска, е вътре."""
    x0, y0, x1, y1 = box
    out = np.zeros((y1 - y0, x1 - x0), bool)
    x = PAR.turned(points - dm.C, dm.R)
    z = x[:, 2]
    ok = z > 1e-9
    if not ok.any():
        return out, out, out
    u = np.round(dm.K[0, 0] * x[ok, 0] / z[ok] + dm.K[0, 2]).astype(np.int64) - x0
    v = np.round(dm.K[1, 1] * x[ok, 1] / z[ok] + dm.K[1, 2]).astype(np.int64) - y0
    inb = (u >= 0) & (v >= 0) & (u < x1 - x0) & (v < y1 - y0)
    out[v[inb], u[inb]] = True
    r = int(np.ceil(spacing * dm.K[0, 0] / np.median(z[ok]))) + 1
    shown = ndimage.maximum_filter(out, size=2 * r + 1)
    # Изрязването е кутията на предмета, разширена с 20% от всяка страна (app/depth.py predict).
    edge = max(2, int(0.02 * max(out.shape) / 1.4))
    return shown, ndimage.binary_erosion(shown, iterations=r + edge), ndimage.binary_erosion(shown, iterations=r)


def untrusted(share: float) -> float:
    """Доколко на дълбочината на предмета не може да се вярва (0: може; 1: не), по дела от повърхността му, за която
    кадрите са съгласни (вижте AGREE_SHINY)."""
    return float(np.clip((AGREE_SHINY - share) / AGREE_RAMP, 0, 1))


def agreeing(frames: list, near: float, measured: list | None = None, margin: float = 0.0,
             views: int | None = None, ask: int | None = None, count: bool = False) -> list:  # fmt: skip
    """За всеки кадър (поза, кутия, дълбочина, ...): пикселите, чиято точка от повърхността поне `views` (AGREE_VIEWS) от
    съседните кадри виждат на същото място (до `near`, световни единици, по техния лъч). Закрита от друга част
    точка не се брои нито за, нито против. През пиксел, после разширено: дълбочината е гладка. С `measured`
    (най-близкото измерено около всеки пиксел на всеки кадър; вижте completed): двойки (тези пиксели, пикселите,
    през чиято точка поне THROUGH_VIEWS съседи виждат нещо с над `margin` по-далечно, без да са потвърдени). count:
    вместо това по колко съседа потвърждават всеки пиксел."""
    views, ask = views or AGREE_VIEWS, ask or AGREE_ASK
    dirs = np.array([f[0][0][2] for f in frames])
    turn = np.degrees(np.arccos(np.clip(dirs @ dirs.T, -1, 1)))

    def one(i):
        (R, C, K), (x0, y0, x1, y1), depth = frames[i][:3]
        z = depth[::2, ::2]
        rows, cols = np.nonzero(z > 0)
        z = z[rows, cols].astype(np.float64)
        u, v = x0 + 2 * cols, y0 + 2 * rows
        X = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], 1)
        X = PAR.turned(X, R.T.astype(np.float64)) + C
        seen, through = np.zeros(len(z), np.int32), np.zeros(len(z), np.int32)
        others = [j for j in np.argsort(turn[i]) if j != i and turn[i, j] >= AGREE_APART][:ask]
        for j in others:
            (Rj, Cj, Kj), (a0, b0, a1, b1), dj = frames[j][:3]
            x = PAR.turned(X - Cj, Rj.astype(np.float64))
            ok = x[:, 2] > 1e-9
            uj = np.full(len(z), -1, np.int64)
            vj = np.full(len(z), -1, np.int64)
            uj[ok] = np.round(Kj[0, 0] * x[ok, 0] / x[ok, 2] + Kj[0, 2]).astype(np.int64) - a0
            vj[ok] = np.round(Kj[1, 1] * x[ok, 1] / x[ok, 2] + Kj[1, 2]).astype(np.int64) - b0
            ok &= (uj >= 0) & (vj >= 0) & (uj < a1 - a0) & (vj < b1 - b0)
            there = np.zeros(len(z))
            there[ok] = dj[vj[ok], uj[ok]]
            seen += ok & (there > 0) & (np.abs(there - x[:, 2]) <= near)
            if measured is not None:
                there[ok] = measured[j][vj[ok], uj[ok]]
                through += ok & (there - x[:, 2] > margin)
        outs = []
        masks = [seen >= views] if not count else [seen]
        if measured is not None:
            masks.append((through >= THROUGH_VIEWS) & (seen < views))
        for mask in masks:
            out = np.zeros(depth[::2, ::2].shape, mask.dtype)
            out[rows, cols] = mask
            outs.append(np.kron(out, np.ones((2, 2), mask.dtype))[: depth.shape[0], : depth.shape[1]])
        return tuple(outs) if measured is not None else outs[0]

    return PAR.each(one, range(len(frames)))


def rim_support(hull_w: trimesh.Trimesh, poses: list) -> np.ndarray:
    """За всеки връх на обвивката (световни координати): в колко кадъра лежи на собственото ѝ очертание в кадъра, с
    погледа по повърхността ѝ. Там очертанието на предмета (маските) я докосва. poses: (R, C, K, кутия) на кадрите."""
    v, n = hull_w.vertices, hull_w.vertex_normals
    tri = hull_w.faces

    def one(pose):
        R, C, K, (x0, y0, x1, y1) = pose
        x = PAR.turned(v - C, R)
        z = np.maximum(x[:, 2], 1e-9)
        u = K[0, 0] * x[:, 0] / z + K[0, 2] - x0
        w = K[1, 1] * x[:, 1] / z + K[1, 2] - y0
        ray = (v - C) / np.linalg.norm(v - C, axis=1, keepdims=True)
        across = np.einsum("ij,ij->i", n, ray)
        front = across[tri].mean(1) < 0  # стените към камерата покриват очертанието на затворената обвивка
        img = Image.new("1", (x1 - x0, y1 - y0), 0)
        draw = ImageDraw.Draw(img)
        for t in tri[front]:
            draw.polygon([(u[t[0]], w[t[0]]), (u[t[1]], w[t[1]]), (u[t[2]], w[t[2]])], fill=1)
        inside = ndimage.distance_transform_edt(np.asarray(img))
        ui = np.clip(np.round(u).astype(int), 0, x1 - x0 - 1)
        wi = np.clip(np.round(w).astype(int), 0, y1 - y0 - 1)
        on = np.flatnonzero((inside[wi, ui] <= RIM_PX) & (np.abs(across) < RIM_ACROSS) & (x[:, 2] > 1e-9))
        # Колко дълбока е ивицата при всяко място от очертанието (клетки от 4 пиксела)
        cell = (wi[on] // 4) * ((x1 - x0) // 4 + 1) + ui[on] // 4
        near, far = np.full(cell.max(initial=0) + 1, np.inf), np.zeros(cell.max(initial=0) + 1)
        np.minimum.at(near, cell, z[on])
        np.maximum.at(far, cell, z[on])
        touched = np.zeros(len(v), bool)
        touched[on[far[cell] - near[cell] <= RIM_DEEP * size]] = True
        return touched

    size = float(np.ptp(v, axis=0).max())
    return np.sum(PAR.each(one, poses), axis=0)


def smooth_keeping_edges(mesh: trimesh.Trimesh, passes: int, turn: float = SMOOTH_TURN,
                         moves: int = SMOOTH_MOVES) -> trimesh.Trimesh:  # fmt: skip
    """Мрежата със загладени нормали на стените (двустранен филтър, Zheng и др. 2011: всяка нормала става средното
    на съседните по връх, претеглени по близост на центровете, по площ и по близост на нормалите) и върхове,
    преместени към тях (Sun и др. 2007)."""
    f = mesh.faces
    rows = np.repeat(np.arange(len(f)), 3)
    shape = (len(f), len(mesh.vertices))
    by_vertex = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, f.ravel())), shape=shape)
    near = (by_vertex @ by_vertex.T).tocoo()
    i, j = near.row[near.row != near.col], near.col[near.row != near.col]
    centre, area, n = mesh.triangles_center, mesh.area_faces, mesh.face_normals.copy()
    reach = float(np.linalg.norm(centre[i] - centre[j], axis=1).mean())
    close = np.exp(-np.sum((centre[i] - centre[j]) ** 2, axis=1) / (2 * reach**2)) * area[j]
    for _ in range(passes):
        w = close * np.exp(-np.sum((n[i] - n[j]) ** 2, axis=1) / (2 * turn**2))
        total = n * area[:, None]
        for k in range(3):
            total[:, k] += np.bincount(i, weights=w * n[j, k], minlength=len(n))
        n = total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-12)
    v = mesh.vertices.copy()
    count = np.maximum(np.bincount(f.ravel(), minlength=len(v)), 1)[:, None]
    for _ in range(moves):
        centre = v[f].mean(1)
        move = np.zeros_like(v)
        for corner in range(3):
            step = n * np.einsum("ij,ij->i", n, centre - v[f[:, corner]])[:, None]
            for k in range(3):
                move[:, k] += np.bincount(f[:, corner], weights=step[:, k], minlength=len(v))
        v += move / count
    return trimesh.Trimesh(v, f, process=False)


def calm_smoothed(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Мрежата със силно загладени спокойни места (вижте CALM_PASSES); останалото както е."""
    heavy = smooth_keeping_edges(mesh, CALM_PASSES, CALM_TURN, CALM_MOVES)
    f = mesh.faces
    rows = np.repeat(np.arange(len(f)), 3)
    shape = (len(f), len(mesh.vertices))
    by_vertex = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, f.ravel())), shape=shape)
    count = np.maximum(np.asarray(by_vertex.sum(0)).ravel(), 1)
    turned = np.sum((mesh.face_normals - heavy.face_normals) ** 2, axis=1)
    for _ in range(CALM_AROUND):  # осреднено през съседните стени
        turned = (by_vertex @ ((by_vertex.T @ turned) / count)) / 3
    # разлика на единични нормали -> градуси (малки ъгли)
    calm = np.clip((CALM_HIGH - np.degrees(np.sqrt(turned))) / (CALM_HIGH - CALM_LOW), 0, 1)
    share = ((by_vertex.T @ calm) / count)[:, None]
    return trimesh.Trimesh(mesh.vertices + share * (heavy.vertices - mesh.vertices), f, process=False)


def calm_dents(mesh: trimesh.Trimesh) -> tuple[trimesh.Trimesh, float]:
    """Мрежата без плитките вълни по равните ѝ места, ако предметът е гладък (вижте DENT_WAVE), и каква част от него е
    гладка. Върховете са решението на задачата "близо до сегашните, но с малка кривина" (тънка плоча)."""
    v, links = np.asarray(mesh.vertices, float), vertex_links(mesh)
    size, one = float(mesh.extents.max()), sparse.identity(len(v), format="csr")
    mean = sparse.diags(1 / np.maximum(np.asarray(links.sum(1)).ravel(), 1)) @ links
    walk = (0.5 * (one + mean)).tocsr()
    ends = v[mesh.edges_unique]
    edge = float(np.linalg.norm(ends[:, 0] - ends[:, 1], axis=1).mean())

    def around(x, reach):
        for _ in range(max(1, round(4 * (reach * size / edge) ** 2))):
            x = walk @ x
        return x

    def bend(reach):
        return np.degrees(np.arccos(np.clip(np.linalg.norm(around(mesh.vertex_normals, reach), axis=1), 0, 1)))

    area = vertex_areas(mesh)
    smooth = float(area[bend(2 * DENT_OVER) < DENT_BEND].sum() / area.sum())
    low, high = DENT_SMOOTH
    much = min((smooth - low) / (high - low), 1.0)
    if much <= 0:
        return mesh, smooth
    flat = np.clip((DENT_BEND - bend(DENT_OVER)) / (0.4 * DENT_BEND), 0, 1)
    flat = np.maximum(np.minimum(flat, around(flat, 0.5 * DENT_OVER)), DENT_EDGE) * much
    stiff = sparse.diags(4 * (DENT_WAVE * size / (2 * np.pi * edge)) ** 2 * flat) @ (mean - one)
    system = (one + stiff.T @ stiff).tocsr()
    first = sparse.diags(1 / system.diagonal())
    move = np.stack([splinalg.cg(system, v[:, k], x0=v[:, k], rtol=1e-6, maxiter=300, M=first)[0] for k in range(3)], 1) - v
    far = np.linalg.norm(move, axis=1, keepdims=True)
    move *= np.minimum(1, DENT_MOST * size / np.maximum(far, 1e-12))
    return trimesh.Trimesh(v + move, mesh.faces, process=False), smooth


def vertex_areas(mesh: trimesh.Trimesh) -> np.ndarray:
    area = np.zeros(len(mesh.vertices))
    for corner in range(3):
        np.add.at(area, mesh.faces[:, corner], mesh.area_faces / 3)
    return area


def vertex_links(mesh: trimesh.Trimesh) -> sparse.csr_matrix:
    e, n = mesh.edges_unique, len(mesh.vertices)
    ones = np.ones(len(e) * 2, np.float32)
    return sparse.csr_matrix((ones, (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(n, n))


def turned_shape(mesh: trimesh.Trimesh, ground_z: float):
    """Тялото на въртене около отвесна ос сред страничните стени на мрежата (вижте TURN_BAND): ("turned", център
    (x, y), височините на поясите, радиусите им) или None."""
    P, N = np.asarray(mesh.vertices, float), np.asarray(mesh.vertex_normals, float)
    size = float(mesh.extents.max())
    tol, band = SNAP_TOL * size, TURN_BAND * size
    level = np.floor((P[:, 2] - ground_z) / band).astype(int)
    mid = (np.arange(TURN_SECTORS) + 0.5) / TURN_SECTORS * 2 * np.pi - np.pi

    def shell(idx, c):
        """Най-външната стена, обърната навън от c, във всеки сектор (nan: няма)."""
        d = P[idx, :2] - c
        r = np.linalg.norm(d, axis=1)
        out = np.einsum("ij,ij->i", N[idx, :2], d) > 0.5 * r
        sector = np.minimum(((np.arctan2(d[:, 1], d[:, 0]) + np.pi) / (2 * np.pi) * TURN_SECTORS).astype(int),
                            TURN_SECTORS - 1)  # fmt: skip
        far = np.full(TURN_SECTORS, np.nan)
        for k in np.unique(sector[out]):
            rs = r[out & (sector == k)]
            if len(rs) >= 3:
                far[k] = np.percentile(rs, 90)
        return far

    def ring(idx, c, tries=4):
        """Окръжността на пояса: (център, радиус) или None, ако стената му не е кръгла."""
        r0 = 0.0
        for k in range(tries):
            far = shell(idx, c)
            ok = np.isfinite(far)
            if k > 0:
                r0 = float(np.median(far[ok])) if ok.any() else 0.0
                ok &= np.abs(np.nan_to_num(far, nan=np.inf) - r0) < tol
            if ok.sum() < TURN_SHARE * TURN_SECTORS:
                return None
            x, y = c[0] + far[ok] * np.cos(mid[ok]), c[1] + far[ok] * np.sin(mid[ok])
            cx, cy, _ = np.linalg.lstsq(np.stack([2 * x, 2 * y, np.ones(len(x))], 1), x * x + y * y, rcond=None)[0]
            c = np.array([cx, cy])
        return c, r0

    rings = {}
    for b in range(0, int(level.max()) + 1):
        idx = np.flatnonzero(level == b)
        if len(idx) >= 3 * TURN_SECTORS:
            got = ring(idx, P[idx, :2].mean(0))
            if got is not None:
                rings[b] = got
    # Най-дългата поредица от пояси един над друг с обща ос.
    best = []
    for b in sorted(rings):
        run = [b]
        while run[-1] + 1 in rings:
            run.append(run[-1] + 1)
        c = np.median([rings[k][0] for k in run], axis=0)
        part = []
        for k in run + [None]:
            if k is not None and np.linalg.norm(rings[k][0] - c) < tol:
                part.append(k)
                continue
            if part and part[0] <= TURN_FOOT and len(part) > len(best):
                best = part
            part = []
    if not best or len(best) * band < TURN_TALL * size:
        return None
    c = np.median([rings[k][0] for k in best], axis=0)
    radii = []
    for k in best:
        far = shell(np.flatnonzero(level == k), c)
        radii.append(np.nanmedian(far))
    radii = ndimage.gaussian_filter1d(np.array(radii), 1.0, mode="nearest")
    return "turned", c, ground_z + (np.array(best) + 0.5) * band, radii


def snap_turned(mesh: trimesh.Trimesh, shape) -> trimesh.Trimesh:
    """Мрежата със страничната стена върху профила на тялото на въртене (вижте turned_shape, TURN_DENT)."""
    P, N = np.asarray(mesh.vertices, float), np.asarray(mesh.vertex_normals, float)
    size = float(mesh.extents.max())
    at, n = on_shape(shape, P)
    with np.errstate(invalid="ignore"):
        off = np.linalg.norm(at - P, axis=1)
    moved = (off < SNAP_WIDE * size) & (np.einsum("ij,ij->i", n, N) > 0.5)
    link, area = vertex_links(mesh), vertex_areas(mesh)
    # Вдлъбнатина, оградена от стената (нагризаното от маските), се запълва до профила.
    rest = np.flatnonzero(~moved)
    dent = np.zeros(len(P), bool)
    if len(rest) and moved.any():
        inside = np.linalg.norm(P[:, :2] - shape[1], axis=1) < np.linalg.norm(at[:, :2] - shape[1], axis=1)
        _, label = csgraph.connected_components(link[rest][:, rest], directed=False)
        for k in np.flatnonzero(np.bincount(label, weights=area[rest]) <= SNAP_PATCH * area.sum()):
            patch = rest[label == k]
            around = np.setdiff1d(link[patch].indices, patch)
            if len(around) and moved[around].mean() >= SNAP_FENCED:
                dent[patch] = inside[patch] & (off[patch] < TURN_DENT * size)
    moved |= dent
    move = np.zeros_like(P)
    move[moved] = (at - P)[moved]
    count = np.maximum(np.asarray(link.sum(1)).ravel(), 1)[:, None]
    for _ in range(SNAP_SPREAD):
        move[~moved] = ((link @ move) / count)[~moved]
    return trimesh.Trimesh(P + move, mesh.faces, process=False)


def round_from(p1, n1, p2, n2):
    """Цилиндърът (ос, точка от оста, радиус) през две точки с нормалите им: оста е напречна и на двете нормали, а
    центърът е там, където те се пресичат, гледани по оста. None, ако нормалите са почти успоредни."""
    axis = np.cross(n1, n2)
    if np.linalg.norm(axis) < 0.2:
        return None
    axis /= np.linalg.norm(axis)
    e1 = n1 - (n1 @ axis) * axis
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    q1, q2 = np.array([p1 @ e1, p1 @ e2]), np.array([p2 @ e1, p2 @ e2])
    m1, m2 = np.array([n1 @ e1, n1 @ e2]), np.array([n2 @ e1, n2 @ e2])
    A = np.stack([m1, -m2], 1)
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    c = q1 + np.linalg.solve(A, q2 - q1)[0] * m1
    return axis, c[0] * e1 + c[1] * e2, float(np.linalg.norm(q1 - c) + np.linalg.norm(q2 - c)) / 2


def on_shape(shape, P: np.ndarray):
    """За равнина ("flat", точка, нормала), цилиндър ("round", ос, точка, радиус) или тяло на въртене ("turned",
    център, височини, радиуси): върховете P, преместени върху формата (безкрайност извън височините на тялото на
    въртене), и нормалата на формата при всеки."""
    if shape[0] == "flat":
        _, c, n = shape
        return P - np.outer((P - c) @ n, n), np.broadcast_to(n, P.shape)
    if shape[0] == "turned":
        _, c, zs, rs = shape
        d = P[:, :2] - c
        d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
        at = np.concatenate([c + d * np.interp(P[:, 2], zs, rs)[:, None], P[:, 2:]], 1)
        n = np.concatenate([d, -np.interp(P[:, 2], zs, np.gradient(rs, zs))[:, None]], 1)
        half = (zs[1] - zs[0]) / 2
        at[(P[:, 2] < zs[0] - half) | (P[:, 2] > zs[-1] + half)] = np.inf
        return at, n / np.linalg.norm(n, axis=1, keepdims=True)
    _, axis, c, r = shape
    rel = P - c
    along = np.outer(rel @ axis, axis)
    out = (rel - along) / np.maximum(np.linalg.norm(rel - along, axis=1, keepdims=True), 1e-12)
    return c + along + out * r, out


def refit(kind: str, P: np.ndarray, N: np.ndarray):
    """Формата от вида, напасната по своите върхове (и нормалите им)."""
    if kind == "flat":
        c = P.mean(0)
        n = np.linalg.svd(P - c, full_matrices=False)[2][2]
        return "flat", c, n if n @ N.mean(0) > 0 else -n
    rows = np.linalg.svd(N, full_matrices=False)[2]
    axis = rows[2]
    e1 = rows[0] - (rows[0] @ axis) * axis
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    x, y = P @ e1, P @ e2
    cx, cy, k = np.linalg.lstsq(np.stack([2 * x, 2 * y, np.ones(len(x))], 1), x * x + y * y, rcond=None)[0]
    return "round", axis, cx * e1 + cy * e2, float(np.sqrt(max(k + cx * cx + cy * cy, 1e-12)))


def snap_shapes(mesh: trimesh.Trimesh, pool: np.ndarray, rng=None) -> tuple[trimesh.Trimesh, list]:
    """Мрежата с върховете от `pool` (булева маска), преместени върху равнините и цилиндрите, намерени сред тях
    (RANSAC: всяка двойка случайни върхове предлага равнина и цилиндър; печели формата с най-много площ), и
    намерените форми с дяла им от повърхността."""
    P, N = np.asarray(mesh.vertices, float), np.asarray(mesh.vertex_normals, float)
    size = float(mesh.extents.max())
    tol, wide, turn = SNAP_TOL * size, SNAP_WIDE * size, np.cos(np.radians(SNAP_TURN))
    area = np.zeros(len(P))
    for corner in range(3):
        np.add.at(area, mesh.faces[:, corner], mesh.area_faces / 3)
    total = area.sum()
    rng = rng or np.random.default_rng(0)

    def fits(shape, idx):
        at, n = on_shape(shape, P[idx])
        return (np.linalg.norm(at - P[idx], axis=1) < tol) & (np.einsum("ij,ij->i", n, N[idx]) > turn)

    free, shapes = pool.copy(), []
    for _ in range(6):
        idx = np.flatnonzero(free)
        if area[idx].sum() < SNAP_FLAT * total or len(idx) < 50:
            break
        need = {"flat": SNAP_FLAT * total, "round": SNAP_ROUND * total}
        bests = {"flat": (0.0, None, None), "round": (0.0, None, None)}  # най-добрата от всеки вид поотделно
        for _ in range(SNAP_TRIES):
            i, j = rng.choice(idx, 2, replace=False)
            found = round_from(P[i], N[i], P[j], N[j])
            for shape in [("flat", P[i], N[i])] + ([("round", *found)] if found and found[2] < 2 * size else []):
                ok = fits(shape, idx)
                covers = area[idx[ok]].sum()
                if covers > bests[shape[0]][0]:
                    bests[shape[0]] = (covers, shape, ok)
        enough = [b for kind, b in bests.items() if b[0] >= need[kind]]
        if not enough:
            break
        best = max(enough, key=lambda b: b[0])
        shape, ok = best[1], best[2]
        for _ in range(3):  # уточняване по своите върхове, докато покрива повече
            again = refit(shape[0], P[idx[ok]], N[idx[ok]])
            more = fits(again, idx)
            if area[idx[more]].sum() <= area[idx[ok]].sum():
                break
            shape, ok = again, more
        free[idx[best[2]]] = False  # и да не се приеме: тези върхове не се опитват пак
        share = area[idx[ok]].sum() / total
        if shape[0] == "round":
            # Пояс от кълбо или бъчва също е "близо до цилиндър", но нормалите му се накланят по оста: на кълбо с
            # радиус r наклонът расте с 1/r на единица път по оста, на цилиндър - с 0.
            along = (P[idx[ok]] - shape[2]) @ shape[1]
            lean = np.polyfit(along, N[idx[ok]] @ shape[1], 1)[0] * shape[3] if np.ptp(along) > 0 else 1.0
            if abs(lean) > SNAP_LEAN:
                continue
        if share >= (SNAP_FLAT if shape[0] == "flat" else SNAP_ROUND):
            shapes.append((shape, share))
            free[idx[ok]] = False
    if not shapes:
        return mesh, []
    # Равнина почти напречна на оста на цилиндър (капак, дъно) става точно напречна: поотделно напаснати, те се
    # разминават с няколко градуса и капакът излиза килнат.
    axes = [shape[1] for shape, _ in shapes if shape[0] == "round"]
    for k, (shape, share) in enumerate(shapes):
        if shape[0] == "flat":
            for axis in axes:
                if abs(shape[2] @ axis) > np.cos(np.radians(SNAP_SQUARE)):
                    shapes[k] = (("flat", shape[1], axis * np.sign(shape[2] @ axis)), share)
    # Всеки връх от pool отива върху формата, до която е близо (SNAP_WIDE) и чиято нормала му е най-близка.
    idx = np.flatnonzero(pool)
    best_fit, target = np.full(len(idx), 0.5), P[idx].copy()  # нормала поне на 60 градуса от тази на формата
    for shape, _ in shapes:
        at, n = on_shape(shape, P[idx])
        like = np.einsum("ij,ij->i", n, N[idx])
        take = (np.linalg.norm(at - P[idx], axis=1) < wide) & (like > best_fit)
        best_fit[take], target[take] = like[take], at[take]
    # Преместването се разнася и към съседните върхове, затихвайки (SNAP_SPREAD осреднявания по ръбовете на мрежата):
    # иначе между преместените и останалите остава назъбено стъпало (при колонката - под ръба на капака).
    move = np.zeros_like(P)
    move[idx] = target - P[idx]
    moved = np.zeros(len(P), bool)
    moved[idx] = np.any(move[idx] != 0, axis=1)
    e = mesh.edges_unique
    ones = np.ones(len(e) * 2, np.float32)
    link = sparse.csr_matrix((ones, (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(len(P), len(P)))
    # Петно от останалите върхове, оградено почти изцяло от преместени (SNAP_FENCED) и не голямо (SNAP_PATCH от
    # повърхността), е част от формите около него: върховете му отиват върху най-близката, ако е до SNAP_FILL (където
    # държи обвивката) или до SNAP_WIDE (където дълбочината е за вярване: шумът по печата върху метала е до
    # толкова, а каквото стърчи повече - копче, дръжка - остава).
    rest = np.flatnonzero(~moved)
    if len(rest):
        _, label = csgraph.connected_components(link[rest][:, rest], directed=False)
        for k in np.flatnonzero(np.bincount(label, weights=area[rest]) <= SNAP_PATCH * total):
            patch = rest[label == k]
            around = np.setdiff1d(link[patch].indices, patch)
            if len(around) == 0 or moved[around].mean() < SNAP_FENCED:
                continue
            near, goal = np.where(pool[patch], SNAP_FILL, SNAP_WIDE) * size, P[patch].copy()
            for shape, _ in shapes:
                at, _ = on_shape(shape, P[patch])
                off = np.linalg.norm(at - P[patch], axis=1)
                goal[off < near], near = at[off < near], np.minimum(near, off)
            move[patch] = goal - P[patch]
        moved[rest] = np.any(move[rest] != 0, axis=1)
    count = np.maximum(np.asarray(link.sum(1)).ravel(), 1)[:, None]
    for _ in range(SNAP_SPREAD):
        move[~moved] = ((link @ move) / count)[~moved]
    return trimesh.Trimesh(P + move, mesh.faces, process=False), shapes


RAYS = 4_000_000  # толкова двойки (стена, отвесен лъч) се проверяват наведнъж
OFF_EDGE = (1.3e-4, 2.9e-4)  # от клетка: лъчите са малко встрани, за да не минава никой точно през ръб между две стени


def enclosed(hull: trimesh.Trimesh, lo: np.ndarray, shape, step: float) -> np.ndarray:
    """Клетките, чийто център е вътре в затворената повърхност: по отвесния лъч през всяка колона се брои колко пъти се
    влиза и излиза. Раздробяването на стените до една клетка (trimesh voxelized) искаше над 2 GB памет."""
    p = (np.asarray(hull.triangles) - lo) / step - [*OFF_EDGE, 0.0]
    a, b, c = p[:, 0], p[:, 1], p[:, 2]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
    first = np.maximum(np.ceil(p[..., :2].min(1)), 0).astype(np.int64)
    last = np.minimum(np.floor(p[..., :2].max(1)), np.array(shape[:2]) - 1).astype(np.int64)
    n = np.maximum(last - first + 1, 0)
    many = n[:, 0] * n[:, 1] * (area != 0)
    cross = np.zeros((shape[0], shape[1], shape[2] + 1), np.int8)
    ends = np.r_[0, np.cumsum(many)]
    at = 0
    while at < len(p):
        to = max(at + 1, int(np.searchsorted(ends, ends[at] + RAYS, "right")) - 1)
        who = np.repeat(np.arange(at, to), many[at:to])
        k = np.arange(len(who)) - (ends[who] - ends[at])
        x, y = first[who, 0] + k // n[who, 1], first[who, 1] + k % n[who, 1]
        A, B, C, S = a[who], b[who], c[who], area[who]
        u = ((B[:, 0] - x) * (C[:, 1] - y) - (C[:, 0] - x) * (B[:, 1] - y)) / S
        v = ((C[:, 0] - x) * (A[:, 1] - y) - (A[:, 0] - x) * (C[:, 1] - y)) / S
        w = 1 - u - v
        hit = (u >= 0) & (v >= 0) & (w >= 0)
        z = (u * A[:, 2] + v * B[:, 2] + w * C[:, 2])[hit]
        up = np.clip(np.ceil(z), 0, shape[2]).astype(np.int64)
        np.add.at(cross, (x[hit], y[hit], up), np.where(S[hit] < 0, 1, -1).astype(np.int8))
        at = to
    inside = np.cumsum(cross, axis=2, dtype=np.int8) != 0
    torn = inside[..., -1]  # колона, която влиза, но не излиза: дупка в повърхността; като съседната ѝ
    if torn.any() and not torn.all():
        i, j = ndimage.distance_transform_edt(torn, return_distances=False, return_indices=True)[:, torn]
        inside[torn] = inside[i, j]
    return inside[..., :-1]


def near(mask: np.ndarray, reach: int) -> np.ndarray:
    """Разстоянието в клетки до най-близката от маската, точно до reach (по-далечните са reach + 1). По осите една след
    друга, с по 2 байта на клетка: distance_transform_edt на scipy иска над 50 и точно тук паметта свършваше."""
    far = (reach + 1) ** 2
    d = np.where(mask, 0, far).astype(np.uint16)
    for axis in range(3):
        line = np.moveaxis(d, axis, 0)
        was = line.copy()
        for k in range(1, min(reach + 1, len(line))):
            np.minimum(line[k:], was[:-k] + np.uint16(k * k), out=line[k:])
            np.minimum(line[:-k], was[k:] + np.uint16(k * k), out=line[:-k])
    return np.sqrt(np.minimum(d, far), dtype=np.float32)


def fill_cracks(vol: np.ndarray, narrow: float, deep: float, band: float) -> int:
    """Запълва на място пукнатините в обема (отрицателно = вътре): празнини, по-тесни от 2 * narrow клетки и влизащи на
    над deep клетки под повърхността наоколо (band: на толкова клетки от нея обемът стига -1). Няколко разминаващи се
    кадъра прорязват такива по гладка стена; истински жлеб е плитък спрямо ширината си, а процеп между две части е
    по-широк. Връща колко клетки са запълнени."""
    reach = int(np.ceil(narrow))
    within = near(near(vol < 0, reach) > narrow, int(np.ceil(narrow + deep)) + 1) - np.float32(narrow)  # под затворената повърхност
    gap = (vol >= 0) & (within > 0)
    core = gap & (within > deep)
    if not core.any():
        return 0
    reach = int(np.ceil(narrow + deep))
    gap &= near(core, reach) <= reach  # от дъното на пукнатината до ръба ѝ
    vol[gap] = -np.minimum(within[gap] / np.float32(band), 1)
    return int(gap.sum())


def hull_distance(hull: trimesh.Trimesh, lo: np.ndarray, shape, step: float, reach: int) -> np.ndarray:
    """Разстояние със знак (световни единици) от клетките на мрежата до обвивката: отрицателно вътре; до reach клетки."""
    inside = enclosed(hull, lo, shape, step)
    if not inside.any():
        raise SystemExit("the visual hull encloses nothing")
    away, within = PAR.each(lambda a: near(a, reach), [inside, ~inside])
    return (away - within) * np.float32(step)  # с float64 всяка мрежа (а те са три) става двойно по-голяма


def floor_sheet(solid: np.ndarray, top: int, radius: float) -> np.ndarray | None:
    """Клетките на тънък лист върху масата, стърчащ от предмета (първите му `top` слоя), или None. Червена кутия върху
    червена възглавница включваше парче от възглавницата: повърхност като на кутията, вътре във всяка маска, но
    по-тънка от всичко по кутията. Тънко = изчезва след морфологично отваряне (кълбо с радиус `radius` клетки);
    стърчащо = на повече от `radius` клетки от оставащото (отварянето закръгля и ръбовете на предмета, но по-малко).
    Не важи, когато по-голямата част от самия предмет е толкова тънка (плосък предмет)."""
    r = max(2.0, radius)
    sub = solid[:, :, : top + int(np.ceil(2 * r))]
    if top <= 0 or not sub.any():
        return None
    core = ndimage.distance_transform_edt(sub) > r
    if not core.any():
        return None
    opened = ndimage.distance_transform_edt(~core) <= r
    if opened.sum() < 0.5 * sub.sum():
        return None
    sheet = sub & ~opened & (ndimage.distance_transform_edt(~opened) > r + 1)
    sheet[:, :, top:] = False
    return sheet if sheet.any() else None


def largest_piece(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Най-голямото свързано парче на мрежата. trimesh split прави отделна мрежа от всяка троха и точно тук паметта
    свършваше, след като сливането вече беше готово (кутия с 1,5 милиона стени)."""
    n = len(verts)
    ends = np.r_[faces[:, :2], faces[:, 1:]].astype(np.int32)
    links = sparse.coo_matrix((np.ones(len(ends), np.int8), (ends[:, 0], ends[:, 1])), shape=(n, n))
    del ends
    of = csgraph.connected_components(links, directed=False)[1]
    keep = of == np.argmax(np.bincount(of[faces[:, 0]]))
    new = np.cumsum(keep, dtype=np.int32) - 1
    return verts[keep], new[faces[keep[faces[:, 0]]]]


def signed_volume(verts: np.ndarray, faces: np.ndarray) -> float:
    a, b, c = (verts[faces[:, k]] - verts[0] for k in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


def landed(frame: tuple, world: np.ndarray) -> tuple[np.ndarray, ...]:
    """Кои от точките world падат в изрязването на кадъра: (номерата им, дълбочината им, колона, ред в изрязването)."""
    (R, C, K), (x0, y0, x1, y1), *_ = frame
    x = PAR.turned(world - C, R)
    zc = x[:, 2]
    ok = zc > 1e-9
    u = np.full(len(x), -1, np.int64)
    v = np.full(len(x), -1, np.int64)
    u[ok] = np.round(K[0, 0] * x[ok, 0] / zc[ok] + K[0, 2]).astype(np.int64) - x0
    v[ok] = np.round(K[1, 1] * x[ok, 1] / zc[ok] + K[1, 2]).astype(np.int64) - y0
    ok &= (u >= 0) & (v >= 0) & (u < x1 - x0) & (v < y1 - y0)
    return np.flatnonzero(ok), zc[ok], u[ok], v[ok]


def seen_empty_from(frames: list, world: np.ndarray) -> np.ndarray:
    """За всяка точка: средната посока (единична) към камерите, които виждат нещо по-далечно зад нея, т.е. за които
    тя е празна; нула, ако няма такива."""
    total = np.zeros((len(world), 3), np.float32)
    for frame in frames:
        idx, zc, u, v = landed(frame, world)
        depth, free = frame[2][v, u], frame[4][v, u]
        idx = idx[np.where(depth > 0, depth, free) > zc]
        way = frame[0][1] - world[idx]
        total[idx] += way / np.maximum(np.sqrt((way**2).sum(1, keepdims=True)), 1e-12)
    long = np.sqrt((total**2).sum(1, keepdims=True))
    return np.where(long > 0, total / np.maximum(long, 1e-12), 0).astype(np.float32)


def vote_block(frames: list, world: np.ndarray, cells: np.ndarray, tsdf: np.ndarray, weight: np.ndarray,
               prev: np.ndarray | None, trunc: float, told: np.ndarray | None = None,
               back: float | None = None, empty: np.ndarray | None = None) -> int:  # fmt: skip
    """Гласовете на всеки кадър за един блок от клетките на обема (world: центровете им; cells: местата им в tsdf и
    weight; два блока нямат обща клетка, затова вървят едновременно, а средното не зависи от реда на гласовете). С
    `prev` (предишния проход) гласовете за повърхност далеч от него отпадат. На повече от back зад повърхността си
    кадърът гласува само за клетки, които са празни единствено за кадри от неговата страна (empty: seen_empty_from за
    всяка клетка; вижте BEHIND). Връща колко гласа са отпаднали."""
    dropped, back = 0, trunc if back is None or empty is None else back
    for frame in frames:
        (_, C, _), _, depth, wmap, fmap, *rest = frame
        idx, zc, u, v = landed(frame, world)
        surface = depth[v, u] > 0
        dep = np.where(surface, depth[v, u], fmap[v, u])
        sd = dep - zc
        # Пикселите на предмета гласуват близо до повърхността си и за празно пространство отпред; другите пиксели
        # само за второто.
        ok = (dep > 0) & (sd >= np.where(surface, -trunc, trunc))
        if back < trunc:
            deep = np.flatnonzero(ok & (sd < -back))
            way, other = C - world[idx[deep]], empty[idx[deep]]
            along = (way * other).sum(1) >= SAME_SIDE * np.sqrt((way**2).sum(1))
            ok[deep] = along | ~other.any(1)
        idx, sd, surface, w = idx[ok], sd[ok], surface[ok], wmap[v[ok], u[ok]]
        sure = rest[0][v[ok], u[ok]] if rest and told is not None else None
        val = np.minimum(1.0, sd / trunc).astype(np.float32)
        cell = cells[idx]
        if prev is not None:
            keep = ~surface | (val >= 1.0) | (np.abs(val - prev[cell]) <= OUTLIER)
            dropped += int((~keep).sum())
            cell, val, surface, w = cell[keep], val[keep], surface[keep], w[keep]
            sure = sure[keep] if sure is not None else None
        if sure is not None:  # колко кадъра са казали нещо за клетката и колко от тях с дълбочина за вярване
            told[1, cell] = np.minimum(told[1, cell], 254) + 1
            told[0, cell[sure]] = np.minimum(told[0, cell[sure]], 254) + 1
        free = val >= 1.0
        w = np.where(surface, w, 1.0)
        w = np.where(free, w * FREE_WEIGHT * np.where(w < 1.0, AI_FREE, 1.0), w).astype(np.float32)
        tsdf[cell] = (tsdf[cell] * weight[cell] + val * w) / (weight[cell] + w)
        weight[cell] += w
    return dropped


def along_outlines(mesh: trimesh.Trimesh, z, to_up: np.ndarray, ground_z: float) -> trimesh.Trimesh:
    """Ръбовете на модела, наместени по очертанията в кадрите (app/rims.py); при грешка моделът остава какъвто е."""
    try:
        views = [(R, C, K, z[f"rim_mask_{i}"]) for i, (R, C, K) in enumerate(zip(z["rim_R"], z["rim_C"], z["rim_K"]))]
        mesh, info = RI.fitted(mesh, views, to_up, ground_z)
        if "after" in info:
            note(f"edges along the outlines of {info['frames']} frames: silhouettes agree {info['before']:.2%} -> "
                 f"{info['after']:.2%}, moved {info['moved']:.2%} of the size on average, {info['most']:.2%} at most"
                 + ("" if info["used"] else "; not better, left as it was"))  # fmt: skip
    except Exception as e:  # noqa: BLE001 (и без това моделът е добър)
        note(f"edges along the outlines: failed ({e!r}), going on without it")
    return mesh


def fuse(dense: Path, inputs: Path, crops_file: Path, out: Path) -> None:
    z = np.load(inputs)
    names = [str(n) for n in z["names"]]
    to_up = z["to_up"].astype(np.float64)
    ground_z = float(z["ground_z"])
    hull = trimesh.Trimesh(z["hull_v"], z["hull_f"], process=False)
    size = float(hull.extents.max())
    step = (float(z["voxel"]) if "voxel" in z.files else VOXEL) * size  # експресни сканирания: по-груби клетки
    pad = max(OUTSIDE, TRUNC) * size + max(TRUNC_CELLS, 3) * step
    lo = hull.bounds[0] - pad
    shape = np.ceil((hull.bounds[1] + pad - lo) / step).astype(int) + 1
    most = float(z["most"]) if "most" in z.files else MAX_VOXELS
    if np.prod(shape) > most:
        grow = (np.prod(shape) / most) ** (1 / 3)
        step *= grow
        shape = np.ceil(shape / grow).astype(int) + 1
    trunc, back = max(TRUNC * size, TRUNC_CELLS * step), BEHIND * step
    note(f"grid {shape[0]}x{shape[1]}x{shape[2]}, cell {step / size:.2%} of the size")

    reach = int(np.ceil(max(OUTSIDE * size, trunc) / step)) + 1  # по-нататък не се пита
    sdf = hull_distance(hull, lo, tuple(shape), step, reach).ravel()
    tsdf = np.clip(sdf / np.float32(trunc), -1, 1)
    rim_cells = np.flatnonzero(np.abs(sdf) <= trunc) if HULL_RIM > 0 else None
    held = None
    active = np.flatnonzero(sdf <= OUTSIDE * size).astype(np.int32)
    inside = np.flatnonzero(sdf < 0)
    del sdf
    pick = np.random.default_rng(0).choice(len(inside), min(len(inside), HULL_POINTS), replace=False)
    spacing = step * (len(inside) / len(pick)) ** (1 / 3)
    cells = np.stack(np.unravel_index(inside[pick], tuple(shape)), 1)
    hull_points = (cells * step + lo) @ to_up
    del inside, pick, cells

    def centres(idx: np.ndarray) -> np.ndarray:
        """Центровете на клетките idx в координатите на камерите; за блок наведнъж, за да не стоят всички в паметта."""
        at = np.stack([a.astype(np.float32) for a in np.unravel_index(idx, tuple(shape))], 1)
        return PAR.turned(at * np.float32(step) + lo.astype(np.float32), to_up.T.astype(np.float32))

    note(f"{len(active) / 1e6:.1f} million cells near the hull")

    maps = {}
    for p in dense.glob("depth*.dmap"):
        with open(p, "rb") as f:
            head = f.read(struct.calcsize(HEADER) + 2 + 1024)
        o = struct.calcsize(HEADER)
        (n,) = struct.unpack_from("<H", head, o)
        maps[Path(head[o + 2 : o + 2 + n].decode("utf-8", "replace")).name] = p
    with np.load(crops_file) as crops:
        prior = PRIOR_NEAR * size if "prior" in crops.files and bool(crops["prior"]) else 0.0
        todo = [(name, crops[f"disp_{i}"], tuple(int(v) for v in crops[f"box_{i}"]), crops[f"inner_{i}"],
                 crops[f"tone_{i}"] if f"tone_{i}" in crops else None)
                for i, name in enumerate(names) if f"disp_{i}" in crops and name in maps]  # fmt: skip

    def only_measured(item):
        name, disp, box = item[:3]
        dm = at_image_size(read_dmap(maps[name]))
        x0, y0, x1, y1 = box
        d = dm.depth[y0:y1, x0:x1]
        d = np.where(dm.conf[y0:y1, x0:x1] >= MIN_CONF, d, 0) if dm.conf is not None else d.copy()
        return (dm.R.astype(np.float32), dm.C.astype(np.float32), dm.K), box, d.astype(np.float32)

    confirmed = [None] * len(todo)
    if CHECK_VIEWS > 0 and len(todo) > CHECK_VIEWS:
        raw = PAR.each(only_measured, todo)
        confirmed = agreeing(raw, CHECK_NEAR * trunc, ask=CHECK_ASK, count=True)
        both = [(int(((c >= CHECK_VIEWS) & (f[2] > 0) & t[3]).sum()), int(((f[2] > 0) & t[3]).sum())) for c, f, t in zip(confirmed, raw, todo)]
        note(f"{sum(b[0] for b in both) / max(1, sum(b[1] for b in both)):.0%} of the measured depth on the object is "
             "confirmed by the depth maps of the neighbouring frames")  # fmt: skip
        del raw

    def prepare(item):
        (name, disp, box, inner, tone), sure = item
        dm = at_image_size(read_dmap(maps[name]))
        allowed, core, tight = hull_view(hull_points, spacing, dm, box)
        got = completed(dm, disp, box, inner, allowed, core, tone, tight, RAW_OFF * trunc, sure, prior)
        if got is None:
            note(f"{name}: AI depth does not fit the depth map, left out")
            return None
        return ((dm.R.astype(np.float32), dm.C.astype(np.float32), dm.K), box, *got)

    # За всеки използваем кадър: (поза, кутия, дълбочина, тегло, празно), запазени за следващите проходи.
    frames = [f for f in PAR.each(prepare, list(zip(todo, confirmed))) if f is not None]
    del confirmed
    used = len(frames)
    note(f"{used} of {len(names)} frames have depth to fuse")
    if used < 3:
        raise SystemExit(f"only {used} frames' depth could be used")
    facings = None
    try:  # подобрения: без тях моделът пак става, затова недостиг на памет в тях не спира сливането
        if SETTLE:
            for i, bend in enumerate(SE.settled([f[:3] for f in frames], size, say=note)):  # на място: без второ копие
                f = frames[i]
                frames[i] = (f[0], f[1], bend(f[2]), f[3], bend(f[4]), *(None if a is None else bend(a) for a in f[5:7]))
        facings = RE.directions(frames) if RELIEF else None
    except MemoryError as e:
        note(f"not enough memory to settle the frames' depths or to see the relief, going on without it ({e})")
    if frames[0][5] is not None:
        # Измерената дълбочина гласува сама (RAW_OFF) само където съседните кадри я потвърждават.
        first = [(f[0], f[1], np.where(f[5] > 0, f[5], f[2])) for f in frames]
        if THROUGH_VIEWS > 0:
            seen = agreeing(first, AGREE_NEAR * trunc, [f[6] for f in frames], THROUGH * trunc)
        else:
            seen = [(a, np.zeros(a.shape, bool)) for a in agreeing(first, AGREE_NEAR * trunc)]
        del first
        takes = [a & (f[5] > 0) for (a, _), f in zip(seen, frames)]
        gone = [g & (f[5] <= 0) & (f[2] > 0) for (_, g), f in zip(seen, frames)]
        took = sum(int(t.sum()) for t in takes) / max(1, sum(int((f[5] > 0).sum()) for f in frames))
        left = sum(int(g.sum()) for g in gone) / max(1, sum(int((f[2] > 0).sum()) for f in frames))
        # Последното: където измерената дълбочина се разминава с AI, без съседите да са я потвърдили.
        frames = [(f[0], f[1], np.where(t, f[5], np.where(g, np.float32(0), f[2])),
                   np.where(t, np.float32(RAW_WEIGHT), np.where(g, np.float32(0), f[3])),
                   np.where(t | g, np.float32(0), f[4]), (f[5] > 0) & ~t & (f[2] > 0))
                  for t, g, f in zip(takes, gone, frames)]  # fmt: skip
        note(f"measured depth votes on its own where the AI depth is off or near the outline: {took:.0%} of it "
             f"confirmed by the neighbouring frames; {left:.1%} of the surface is seen through by them and left out")
        del seen, takes, gone
    else:
        frames = [(*f[:5], None) for f in frames]
    # Към всеки кадър: къде на дълбочината му може да се вярва (съгласна със съседите, или измерен фон извън предмета).
    # shiny: доколко на дълбочината на целия предмет не може да се вярва (0: може; 1: не), по дела от повърхността,
    # за която кадрите са съгласни. Само тогава несъгласната дълбочина губи глас и обвивката се налага.
    shiny = 0.0
    if AGREE_VIEWS > 0 and HULL_RIM > 0:
        sure = agreeing(frames, AGREE_NEAR * trunc)
        share = np.mean([a[f[2] > 0].mean() for a, f in zip(sure, frames)])
        shiny = untrusted(float(share))
        note(f"frames agree on {share:.0%} of the surface they see: "
             + ("the depth is trusted" if shiny == 0 else f"the outlines' shape holds where they do not ({shiny:.0%})"))
        unsure = np.float32(1 - shiny * (1 - UNSURE))
        doubt = [np.float32(1) if f[5] is None else np.where(f[5] & ~a, np.float32(UNSURE), np.float32(1))
                 for a, f in zip(sure, frames)]  # fmt: skip
        frames = [(*f[:3], f[3] * np.where(a, np.float32(1), unsure) * d, f[4], a | (f[2] <= 0))
                  for a, d, f in zip(sure, doubt, frames)]  # fmt: skip
        del sure, doubt
    else:
        frames = [(*f[:5], np.ones(f[2].shape, bool)) for f in frames]
    if shiny == 0:
        rim_cells = None
    told = np.zeros((2, len(tsdf)), np.uint8) if rim_cells is not None else None  # за вярване, всички

    wide = np.ceil(shape / SIDE_CELLS).astype(int)  # по-едра мрежа: посоките се менят бавно, а паметта е 27 пъти по-малко
    empty = None
    if back < trunc:
        big = np.arange(np.prod(wide))

        def middles(idx: np.ndarray) -> np.ndarray:
            at = np.stack([a.astype(np.float32) for a in np.unravel_index(idx, tuple(wide))], 1)
            at = at * np.float32(SIDE_CELLS) + np.float32((SIDE_CELLS - 1) / 2)
            return PAR.turned(at * np.float32(step) + lo.astype(np.float32), to_up.T.astype(np.float32))

        empty = np.concatenate(PAR.each(lambda s: seen_empty_from(frames, middles(big[s : s + BLOCK])),
                                        range(0, len(big), BLOCK)))  # fmt: skip

    def vote(tsdf: np.ndarray, weight: np.ndarray, prev: np.ndarray | None) -> int:
        def some(s: int) -> int:
            at = active[s : s + BLOCK]
            sides = None
            if empty is not None:
                sides = empty[np.ravel_multi_index([a // SIDE_CELLS for a in np.unravel_index(at, tuple(shape))], tuple(wide))]
            return vote_block(frames, centres(at), at, tsdf, weight, prev, trunc, told, back, sides)

        return sum(PAR.each(some, range(0, len(active), BLOCK)))

    passes = (int(z["passes"]) if "passes" in z.files else PASSES) if OUTLIER > 0 else 1
    empty_tsdf, prev = tsdf, None
    for k in range(passes):
        tsdf = weight = None  # от предишния проход остава само prev
        tsdf, weight = empty_tsdf.copy(), np.full(empty_tsdf.shape, HULL_WEIGHT, np.float32)
        if told is not None:
            told[:] = 0
        dropped = vote(tsdf, weight, prev)
        prev = tsdf
        note(f"pass {k + 1}: {dropped / 1e6:.1f} million votes left out as far from the others")
    if rim_cells is not None:
        # Обвивката там, където очертанията я докосват, но само доколкото никой кадър с дълбочина за вярване не
        # казва друго за това място (told: колко такива кадъра): фигурка - косата и ръцете остават от дълбочината,
        # гланцовите очи и лъскавият метал - от обвивката.
        sup = rim_support(trimesh.Trimesh(hull.vertices @ to_up, hull.faces, process=False),
                          [(R, C, K, box) for (R, C, K), box, *_ in frames])  # fmt: skip
        at = np.stack(np.unravel_index(rim_cells, tuple(shape)), 1) * step + lo
        _, near = cKDTree(hull.vertices).query(at, workers=-1)
        full = np.minimum(sup, RIM_FULL) / RIM_FULL
        _, around = cKDTree(hull.vertices).query(hull.vertices, k=min(RIM_NEAR, len(sup)), workers=-1)
        full = np.minimum(full[around].mean(1) / RIM_ENOUGH, 1.0)
        share = told[0, rim_cells] / np.maximum(told[1, rim_cells], 1)
        doubt = np.clip((RIM_SHARE - share) / (RIM_SHARE / 2), 0, 1)
        extra = (shiny * HULL_RIM * full[near] * doubt).astype(np.float32)
        tsdf[rim_cells] = (tsdf[rim_cells] * weight[rim_cells] + empty_tsdf[rim_cells] * extra) / (
            weight[rim_cells] + extra
        )
        weight[rim_cells] += extra
        held = np.zeros(len(tsdf), bool)  # където обвивката държи (за snap_shapes)
        held[rim_cells] = extra >= SNAP_HELD * shiny * HULL_RIM
        note(f"outlines touch {np.mean(sup >= RIM_FULL):.0%} of the hull in {RIM_FULL}+ frames; the hull holds "
             f"{np.mean(extra > 0.5 * HULL_RIM):.0%} of the cells at its surface")  # fmt: skip
        del at, near, extra, doubt, told
    del empty_tsdf, prev
    note(f"{used} of {len(names)} frames fused")

    del frames, active, todo  # заглаждането и мрежата също искат памет
    vol, wv = tsdf.reshape(tuple(shape)), np.minimum(weight, 50, out=weight).reshape(tuple(shape))
    vol *= wv
    ndimage.gaussian_filter(vol, BLUR, output=vol)
    ndimage.gaussian_filter(wv, BLUR, output=wv)
    vol /= np.maximum(wv, 1e-6, out=wv)
    del tsdf, weight, wv
    if np.isfinite(ground_z):  # нищо под масата: плоско затворено дъно
        zs = lo[2] + np.arange(shape[2]) * step
        vol[:, :, zs < ground_z] = 1.0
        flap = float(z["flap"]) if "flap" in z.files else FLAP
        sheet = floor_sheet(vol < 0, int(np.searchsorted(zs, ground_z + FLOOR_BAND * size)), flap * size / step)
        if sheet is not None:
            vol[:, :, : sheet.shape[2]][sheet] = 1.0
            note(f"thin sheet on the table cut off: {sheet.sum() * step**3 / size**3:.2%} of the size cubed")
    vol[[0, -1]] = vol[:, [0, -1]] = vol[:, :, [0, -1]] = 1.0  # затворено при границата на мрежата
    if CRACK_DEEP > 0:
        try:
            filled = fill_cracks(vol, CRACK_NARROW, CRACK_DEEP, trunc / step)
            note(f"cracks filled: {filled * step**3 / size**3:.4%} of the size cubed")
        except MemoryError as e:
            note(f"not enough memory to look for cracks, going on without it ({e})")
    verts, faces, _, _ = measure.marching_cubes(vol, 0.0)
    del vol
    verts, faces = largest_piece(verts, faces)
    verts = verts.astype(np.float64) * step + lo
    if signed_volume(verts, faces) < 0:
        faces = faces[:, ::-1]
    note(f"surface: {len(faces)} triangles")
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(verts, np.ascontiguousarray(faces)))
    del verts, faces
    ms.apply_coord_taubin_smoothing(stepsmoothnum=5)  # стъпалата на мрежата
    if ms.current_mesh().face_number() > FACES:
        ms.meshing_decimation_quadric_edge_collapse(targetfacenum=FACES, preservenormal=True, preservetopology=True)
    m = ms.current_mesh()
    mesh = trimesh.Trimesh(m.vertex_matrix(), m.face_matrix())
    fused, shapes = mesh, []
    try:
        if SMOOTH_PASSES > 0:
            mesh = smooth_keeping_edges(mesh, SMOOTH_PASSES)
            if CALM_PASSES > 0:
                mesh = calm_smoothed(mesh)
            if DENT_WAVE > 0:
                mesh, smooth = calm_dents(mesh)
                note(f"smooth: {smooth:.0%} of the surface{'' if smooth > DENT_SMOOTH[0] else ', dents are left as they are'}")
                if facings and shiny == 0 and smooth > DENT_SMOOTH[0]:
                    much = min((smooth - DENT_SMOOTH[0]) / (DENT_SMOOTH[1] - DENT_SMOOTH[0]), 1.0)
                    try:
                        mesh = RE.bent(mesh, *RE.targets(mesh, facings, to_up), much)
                        note("shallow relief put back from the directions seen in the frames")
                    except MemoryError as e:
                        note(f"not enough memory for the shallow relief, going on without it ({e})")
        if "rim_K" in z.files:
            mesh = along_outlines(mesh, z, to_up, ground_z)
        if held is not None and SNAP_TOL > 0:
            at = np.clip(np.round((mesh.vertices - lo) / step).astype(int), 0, shape - 1)
            pool = ndimage.binary_dilation(held.reshape(tuple(shape)))[at[:, 0], at[:, 1], at[:, 2]]
            mesh, shapes = snap_shapes(mesh, pool)
            note(f"the hull holds {pool.mean():.0%} of the surface; exact shapes there: "
                 + (", ".join(f"{s[0]} {share:.0%}" for s, share in shapes) or "none"))  # fmt: skip
        if TURN_TALL > 0 and np.isfinite(ground_z) and not any(s[0] == "round" for s, _ in shapes):
            turned = turned_shape(mesh, ground_z)
            if turned is not None:
                mesh = snap_turned(mesh, turned)
                tall, wide = np.ptp(turned[2]) + TURN_BAND * size, 2 * float(np.median(turned[3]))
                note(f"turned shape on the table: {tall / size:.0%} of the size tall, {wide / size:.0%} wide")
        if not np.isfinite(mesh.vertices).all():
            raise ValueError("vertices are not finite")
    except Exception as e:  # тогава повърхността остава както е слята: и без това е добра
        note(f"smoothing or exact shapes failed ({e!r}); the surface as fused")
        mesh, shapes = fused, []
    mesh.export(out)
    # Посоките на намерените форми (оста на цилиндър, нормалата на равнина), за изправяне на модела по тях.
    ups = [{"kind": s[0], "up": [float(v) for v in (s[1] if s[0] == "round" else s[2])], "share": float(share)}
           for s, share in shapes]  # fmt: skip
    out.with_suffix(".json").write_text(json.dumps({"frames": used, "total": len(names), "shapes": ups}))


if __name__ == "__main__":
    fuse(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
