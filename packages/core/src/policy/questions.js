export function validateQuestions(value) {
  if (!Array.isArray(value) || !value.length || value.length>12) throw new Error('问题数量无效')
  return value.map(q=>{
    if (!q || typeof q.question!=='string' || !q.question.trim() || q.question.length>4000) throw new Error('问题内容无效')
    const options=q.options || []
    if(!Array.isArray(options)||options.length>30)throw new Error('问题选项无效')
    const labels=new Set()
    const normalized=options.map(o=>{
      if(!o||typeof o.label!=='string'||!o.label.trim()||o.label.length>300||labels.has(o.label))throw new Error('问题选项无效')
      labels.add(o.label)
      return {label:o.label,description:typeof o.description==='string'?o.description.slice(0,2000):''}
    })
    if(q.custom===false&&!options.length)throw new Error('问题没有可用的回答方式')
    return {question:q.question,header:typeof q.header==='string'?q.header.slice(0,100):'',options:normalized,multiple:q.multiple===true,custom:q.custom!==false}
  })
}
export function questionDecision(details, answers) {
  const questions=validateQuestions(JSON.parse(details).questions)
  if(answers===null)return JSON.stringify({answers:null})
  if(!Array.isArray(answers)||answers.length!==questions.length)throw new Error('问题答案数量不匹配')
  for(let i=0;i<questions.length;i++){
    const values=answers[i],q=questions[i]
    if(!Array.isArray(values)||values.length>30||(!q.multiple&&values.length>1)||new Set(values).size!==values.length)throw new Error('问题答案无效')
    for(const value of values)if(typeof value!=='string'||!value.trim()||value.length>4000||(!q.custom&&!q.options.some(o=>o.label===value)))throw new Error('问题答案无效')
  }
  // Keep each question's position for partial answers; null remains the whole-group skip.
  const result=JSON.stringify({answers:answers.every(values=>values.length===0)?null:answers})
  if(result.length>50000)throw new Error('问题答案过长')
  return result
}
