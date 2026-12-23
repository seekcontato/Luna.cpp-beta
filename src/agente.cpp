#include "luna/agente.h"
#include <algorithm>
#include <cctype>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>
namespace fs = std::filesystem;
namespace luna {
static std::string trim(std::string s){ size_t a=0; while(a<s.size()&&std::isspace((unsigned char)s[a]))a++; size_t b=s.size(); while(b>a&&std::isspace((unsigned char)s[b-1]))b--; return s.substr(a,b-a); }
static std::string corta(std::string s,size_t n=3000){ if(s.size()>n){s.resize(n); s+="\n[...cortado]";} return s; }
static std::string minusculas(std::string s){ for(auto&ch:s) ch=std::tolower((unsigned char)ch); return s; }

bool ferramenta_precisa_aprovacao(const std::string& nome){
  std::string n=minusculas(trim(nome));
  return n=="lembrar" || n=="esquecer";
}
bool resposta_aprovacao(const std::string& linha){
  std::string r=minusculas(trim(linha));
  return r=="s" || r=="sim" || r=="y" || r=="yes";
}

ChamadaFerramenta parse_ferramenta(const std::string& t){
  ChamadaFerramenta c; auto i=t.find("<ferramenta>");
  if(i==std::string::npos){ // modelo pequeno as vezes responde so "ler:nota.txt"
    std::string linha=trim(t.substr(0,t.find('\n')));
    for(const char* n:{"listar","ler","buscar","hora","notas","lembrar","esquecer"}){ std::string pre=std::string(n)+":";
      if(linha.rfind(pre,0)==0){ c.achou=true; c.nome=n; c.argumento=trim(linha.substr(pre.size())); return c; } }
    return c; }
  auto j=t.find("</ferramenta>",i); if(j==std::string::npos) return c;
  std::string dentro=trim(t.substr(i+12,j-(i+12))); auto p=dentro.find(':');
  c.nome=minusculas(trim(p==std::string::npos?dentro:dentro.substr(0,p)));
  c.argumento=p==std::string::npos?"":trim(dentro.substr(p+1));
  c.achou=!c.nome.empty(); return c;
}

// Resolve symlinks do trecho que existe (o resto, ainda inexistente, entra
// normalizado): link dentro da pasta apontando pra fora NAO escapa.
static fs::path resolver(const fs::path& p){
  std::error_code ec;
  fs::path abs=fs::absolute(p,ec); if(ec) abs=p;
  fs::path resto;
  fs::path atual=abs;
  while(!atual.empty() && !fs::exists(fs::symlink_status(atual,ec))){
    resto=atual.filename()/resto;
    if(atual==atual.parent_path()) break;
    atual=atual.parent_path();
  }
  fs::path canon=fs::canonical(atual,ec);
  if(ec) canon=fs::weakly_canonical(atual,ec);
  return resto.empty()?canon:fs::weakly_canonical(canon/resto,ec);
}
static bool dentro_da_base(const fs::path& base,const fs::path& alvo){
  std::string bs=resolver(base).string(), as=resolver(alvo).string();
  return as==bs || (as.size()>bs.size() && as.compare(0,bs.size(),bs)==0 && as[bs.size()]=='/');
}
// Caminho relativo seguro dentro da base; vazio se absoluto ou escapar.
static fs::path caminho_seguro(const fs::path& base,const std::string& arg){
  if(arg.empty()) return {};
  fs::path rel(arg);
  if(rel.is_absolute()) return {};
  fs::path alvo=base/rel;
  return dentro_da_base(base,alvo)?alvo:fs::path{};
}

// ---- memoria de notas/fatos: um unico arquivo dentro da pasta-base ----
static const char* kArquivoNotas="luna-notas.txt";
static constexpr size_t kMaxFato=500;        // bytes por fato
static constexpr size_t kMaxMemoria=256*1024; // teto do arquivo de notas

static fs::path arquivo_notas(const fs::path& base){ return base/kArquivoNotas; }
// O arquivo de notas nao pode ser link pra fora nem escapar da sandbox.
static bool notas_seguras(const fs::path& base){
  std::error_code ec; fs::path f=arquivo_notas(base);
  if(fs::is_symlink(fs::symlink_status(f,ec))) return false;
  return dentro_da_base(base,f);
}
static std::string ler_notas(const fs::path& base){
  if(!notas_seguras(base)) return "erro: arquivo de notas fora da pasta permitida";
  std::ifstream in(arquivo_notas(base),std::ios::binary);
  if(!in) return "(sem notas ainda)";
  std::ostringstream o; o<<in.rdbuf();
  return trim(o.str()).empty()?"(sem notas ainda)":corta(o.str());
}
// Um fato = uma linha limpa: sem quebra de linha/controle, teto de tamanho.
static std::string limpar_fato(const std::string& arg){
  std::string s;
  for(unsigned char ch:arg){
    if(ch=='\n'||ch=='\r'||ch=='\t') s+=' ';
    else if(ch>=0x20 && ch!=0x7f) s+=(char)ch;
  }
  s=trim(s);
  if(s.size()>kMaxFato){ s.resize(kMaxFato);
    while(!s.empty() && ((unsigned char)s.back()&0xC0)==0x80) s.pop_back();
    if(!s.empty() && (unsigned char)s.back()>=0xC0) s.pop_back(); // nao partir UTF-8
    s=trim(s); }
  return s;
}
static std::string agora(){
  std::time_t t=std::time(nullptr); char buf[64];
  std::strftime(buf,sizeof buf,"%d/%m/%Y %H:%M",std::localtime(&t));
  return buf;
}
static std::string gravar_fato(const fs::path& base,const std::string& arg){
  std::string fato=limpar_fato(arg);
  if(fato.empty()) return "erro: lembrar precisa de um fato (ex: lembrar:o gato se chama Breg)";
  if(!notas_seguras(base)) return "erro: arquivo de notas fora da pasta permitida; nada foi gravado";
  std::error_code ec; fs::path f=arquivo_notas(base);
  std::string atual;
  { std::ifstream in(f,std::ios::binary); if(in){ std::ostringstream o; o<<in.rdbuf(); atual=o.str(); } }
  if(atual.find(fato)!=std::string::npos) return "esse fato ja estava guardado; nada mudou";
  if(atual.size()>=kMaxMemoria) return "erro: memoria cheia ("+std::to_string(kMaxMemoria/1024)+" KB); apague algo com esquecer:termo";
  std::ofstream out(f,std::ios::binary|std::ios::app);
  if(!out) return "erro: nao consegui gravar em "+std::string(kArquivoNotas);
  if(!atual.empty() && atual.back()!='\n') out<<"\n";
  out<<"- ["<<agora()<<"] "<<fato<<"\n";
  out.flush();
  if(!out) return "erro: falha ao gravar em "+std::string(kArquivoNotas);
  (void)ec;
  return "guardado em "+std::string(kArquivoNotas)+": "+fato;
}
static std::string apagar_notas(const fs::path& base,const std::string& arg){
  std::string termo=limpar_fato(arg);
  if(termo.empty()) return "erro: esquecer precisa de um termo (ex: esquecer:Breg)";
  if(!notas_seguras(base)) return "erro: arquivo de notas fora da pasta permitida; nada foi apagado";
  fs::path f=arquivo_notas(base);
  std::ifstream in(f,std::ios::binary);
  if(!in) return "nenhuma nota para apagar (memoria vazia)";
  std::vector<std::string> ficam; std::string linha; int apagadas=0;
  while(std::getline(in,linha)){
    if(linha.find(termo)!=std::string::npos) apagadas++;
    else ficam.push_back(linha);
  }
  in.close();
  if(!apagadas) return "nenhuma nota contem '"+termo+"'; nada mudou";
  // Reescreve via temporario na mesma pasta + rename (sem deixar meio arquivo).
  fs::path tmp=base/".luna-notas.tmp"; std::error_code ec;
  if(fs::is_symlink(fs::symlink_status(tmp,ec)) || !dentro_da_base(base,tmp))
    return "erro: caminho temporario inseguro; nada foi apagado";
  { std::ofstream out(tmp,std::ios::binary|std::ios::trunc);
    if(!out) return "erro: nao consegui reescrever as notas; nada foi apagado";
    for(auto&l:ficam) out<<l<<"\n";
    out.flush(); if(!out){ fs::remove(tmp,ec); return "erro: falha ao reescrever as notas"; } }
  fs::rename(tmp,f,ec);
  if(ec){ fs::remove(tmp,ec); return "erro: nao consegui concluir a exclusao das notas"; }
  return "apaguei "+std::to_string(apagadas)+" nota(s) com '"+termo+"' de "+kArquivoNotas;
}

std::string descrever_proposta(const std::string& pasta_base,
                               const std::string& nome,
                               const std::string& argumento){
  fs::path base=pasta_base.empty()?".":pasta_base;
  std::string onde=(base/kArquivoNotas).string();
  if(minusculas(trim(nome))=="lembrar")
    return "Gravar na memoria ("+onde+"):\n  "+limpar_fato(argumento);
  if(minusculas(trim(nome))=="esquecer")
    return "Apagar da memoria ("+onde+") as notas que contem:\n  "+limpar_fato(argumento);
  return "";
}

std::string executar_ferramenta_aprovada(const std::string& pasta_base,const std::string& nome_bruto,const std::string& arg,bool aprovado){
  std::string nome=minusculas(trim(nome_bruto));
  fs::path base=pasta_base.empty()?".":pasta_base; std::error_code ec;
  if(ferramenta_precisa_aprovacao(nome)){
    if(!aprovado) return "recusado pelo usuario: nada foi gravado nem apagado";
    return nome=="lembrar"?gravar_fato(base,arg):apagar_notas(base,arg);
  }
  if(nome=="notas") return ler_notas(base);
  if(nome=="listar"){
    fs::path dir=arg.empty()?base:caminho_seguro(base,arg);
    if(dir.empty()) return "erro: fora da pasta permitida";
    std::ostringstream o; int n=0;
    for(auto&e:fs::directory_iterator(dir,ec)){ if(n++>=100){o<<"[...mais arquivos]\n";break;} o<<(e.is_directory(ec)?"[pasta] ":"")<<e.path().filename().string()<<"\n"; }
    return ec?"erro: nao consegui listar (se era um arquivo, use ler:)":corta(o.str().empty()?"(pasta vazia)":o.str());
  }
  if(nome=="ler"){
    fs::path f=caminho_seguro(base,arg);
    if(f.empty()) return "erro: caminho fora da pasta permitida";
    std::ifstream in(f,std::ios::binary); if(!in) return "erro: arquivo nao encontrado";
    std::ostringstream o; o<<in.rdbuf(); return corta(o.str());
  }
  if(nome=="buscar"){
    if(arg.empty()) return "erro: buscar precisa de um termo";
    std::ostringstream o; int achados=0;
    for(auto it=fs::recursive_directory_iterator(base,ec); !ec && it!=fs::recursive_directory_iterator(); it.increment(ec)){
      if(achados>=30) break;
      if(it->is_symlink(ec)) continue; // link nao e seguido (sandbox)
      if(!it->is_regular_file(ec)) continue;
      if(it->file_size(ec)>512*1024) continue;
      std::ifstream in(it->path()); std::string linha; int nl=0;
      while(std::getline(in,linha)){ nl++; if(linha.find(arg)!=std::string::npos){ o<<fs::relative(it->path(),base,ec).string()<<":"<<nl<<": "<<linha.substr(0,160)<<"\n"; if(++achados>=30) break; } }
    }
    return achados?corta(o.str()):"nenhum resultado para: "+arg;
  }
  if(nome=="hora") return agora();
  return "erro: ferramenta desconhecida '"+nome+"'. Use listar, ler, buscar, hora, notas, lembrar ou esquecer.";
}
std::string executar_ferramenta(const std::string& pasta_base,const std::string& nome,const std::string& arg){
  // Sem aprovacao explicita, escrita nunca acontece por este caminho.
  return executar_ferramenta_aprovada(pasta_base,nome,arg,false);
}
std::string memoria_para_contexto(const std::string& pasta_base){
  fs::path base=pasta_base.empty()?".":pasta_base;
  std::string notas=ler_notas(base);
  if(notas=="(sem notas ainda)" || notas.rfind("erro",0)==0) return "";
  return corta(notas,1200); // ctx do A32 e pequeno: memoria entra cortada
}
std::string instrucoes_agente(){
  return "Voce e um agente local com ferramentas. REGRA: se a tarefa pede conteudo de arquivo, lista de arquivos, busca ou memoria, sua PRIMEIRA resposta deve ser SOMENTE a linha da ferramenta, sem nenhuma outra palavra.\n"
         "Exemplos:\nTarefa: leia nota.txt\nResposta: <ferramenta>ler:nota.txt</ferramenta>\n"
         "Tarefa: quais arquivos tem aqui?\nResposta: <ferramenta>listar:</ferramenta>\n"
         "Tarefa: procure a palavra gato\nResposta: <ferramenta>buscar:gato</ferramenta>\n"
         "Tarefa: guarde que meu gato se chama Breg\nResposta: <ferramenta>lembrar:meu gato se chama Breg</ferramenta>\n"
         "Tarefa: o que voce lembra de mim?\nResposta: <ferramenta>notas:</ferramenta>\n"
         "Ferramentas de leitura: listar, ler:arquivo, buscar:termo, hora, notas. "
         "Memoria: lembrar:fato grava e esquecer:termo apaga, MAS so com aprovacao do usuario na tela [s/N]; "
         "nunca diga que guardou/apagou antes do resultado da ferramenta. "
         "Depois do resultado, responda em portugues, curto, sem inventar.";
}
}
